"""Tests for the /api/files/* server-side file picker endpoints.

Covers:
  * /api/files/roots             -- the single projects/ root is reported
  * /api/files/list              -- happy path, ext filter, directory ordering
  * /api/files/stat              -- file + directory metadata
  * /api/files/read              -- text content + size cap behaviour
  * Path validation              -- '..' rejection, outside-root rejection
  * Sidebar partial + JS         -- the persistent sidebar is included in
                                    every tab and the supporting JS / CSS
                                    is served

Backend contract:  docs/web/web-api.md  §  /api/files/*
"""
from __future__ import annotations

from pathlib import Path

import pytest


# --------------------------------------------------------------------- #
#  Fixtures                                                             #
# --------------------------------------------------------------------- #


@pytest.fixture
def picker_root(isolated_projects_root: Path):
    """The test's own projects tree -- the one door pointed at it
    (`isolated_projects_root`), which the picker's root is -- holding a few
    sample files to browse."""
    root = isolated_projects_root
    (root / "water.xyz").write_text(
        "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"
    )
    (root / "config.json").write_text('{"engine": "pyscf"}\n')
    (root / "notes.txt").write_text("scratch\n")
    sub = root / "spectrum" / "BDT"
    sub.mkdir(parents=True)
    (sub / "water_spectra.spectra.json").write_text('{"schema_version": 2}\n')
    (sub / ".hidden").write_text("dotfile\n")
    return root


#: Every test browses the sample tree, asked for or not.
pytestmark = pytest.mark.usefixtures("picker_root")


# --------------------------------------------------------------------- #
#  /api/files/roots                                                     #
# --------------------------------------------------------------------- #


class TestFilesRoots:

    def test_roots_lists_single_projects_root(self, web_client, picker_root):
        """A second picker root would put files outside the projects tree one
        click away on every tab.

        `web-api.md` § 4 (`GET /api/files/roots`) and `job-contracts.md` § 2.5:
        `projects/` is the one tree the browser browses. The route also owes
        the sidebar `path` / `label` / `exists` per root -- without `exists`
        the header cannot tell a missing root from an empty one. The roots
        are the one door's answer, pointed at the test's own tree, so this
        holds the root set and the envelope both.
        """
        # Single root by design (v1): just projects/.  No CWD, no
        # user-configurable additions.  Plural return shape preserved
        # so future re-addition of multi-root is a one-line change.
        r = web_client.get("/api/files/roots")
        assert r.status_code == 200
        j = r.get_json()
        assert j["ok"] is True
        assert len(j["roots"]) == 1
        assert j["roots"][0]["path"] == str(picker_root.resolve())
        assert j["roots"][0]["label"] == "projects"
        assert j["roots"][0]["exists"] is True


# --------------------------------------------------------------------- #
#  /api/files/list                                                      #
# --------------------------------------------------------------------- #


class TestFilesList:

    def test_list_root_returns_entries(self, web_client, picker_root):
        """Files sorted ahead of directories would make the sidebar unnavigable
        -- the folders a user is looking for scroll off under a long file list.

        `web-api.md` § 4 (`GET /api/files/list`) and `projects.md` § 4:
        directories first, then files by name.
        """
        r = web_client.get(f"/api/files/list?path={picker_root}")
        assert r.status_code == 200
        j = r.get_json()
        names = [e["name"] for e in j["entries"]]
        # Directories sort first, then files.
        assert names[0] == "spectrum"   # only dir
        # Files follow, sorted by name.
        assert "config.json" in names
        assert "notes.txt" in names
        assert "water.xyz" in names
        # The hidden file inside spectrum/BDT/.hidden isn't at this level;
        # what matters is the top-level listing didn't expose anything
        # starting with a dot.
        assert all(not e["name"].startswith(".") for e in j["entries"])

    def test_list_filters_hidden_entries(self, web_client, picker_root):
        """A listing that stopped filtering dotfiles would show `.git`,
        `.binsnapshots` and `.molbuilder_workspace` as ordinary browsable
        folders, inviting a user to delete storage a run depends on.

        `projects.md` § 4 (what the sidebar shows) and `web-api.md` § 4. This
        is the only test that reaches the hidden filter with a dotfile actually
        present.
        """
        r = web_client.get(
            f"/api/files/list?path={picker_root}/spectrum/BDT"
        )
        assert r.status_code == 200
        j = r.get_json()
        names = [e["name"] for e in j["entries"]]
        assert "water_spectra.spectra.json" in names
        assert ".hidden" not in names

    def test_list_ext_filter(self, web_client, picker_root):
        """A filter that also hid directories would strand every matching file
        that lives one folder down: the user cannot navigate to what the filter
        is for.

        `web-api.md` § 4 (`GET /api/files/list`, `ext=`): the filter narrows
        FILES only.
        """
        r = web_client.get(
            f"/api/files/list?path={picker_root}&ext=.xyz,.json"
        )
        assert r.status_code == 200
        names = [e["name"] for e in r.get_json()["entries"]]
        # Filter applies to FILES only -- directories must pass through
        # so the user can navigate to find filtered files inside.
        assert "spectrum" in names           # directory: always shown
        assert "water.xyz" in names          # matches .xyz
        assert "config.json" in names        # matches .json
        assert "notes.txt" not in names      # not in filter

    def test_list_ext_filter_normalises_no_dot(self, web_client, picker_root):
        """A caller writing `ext=xyz` instead of `ext=.xyz` gets an empty
        folder and no error -- the failure is silent, which is why it is pinned
        rather than left to review.

        `web-api.md` § 4 (`GET /api/files/list`).
        """
        # ext=xyz (no leading dot) should behave the same as ext=.xyz
        r = web_client.get(f"/api/files/list?path={picker_root}&ext=xyz")
        names = [e["name"] for e in r.get_json()["entries"]]
        assert "water.xyz" in names
        assert "config.json" not in names

    def test_list_entries_carry_kind_size_mtime(self, web_client, picker_root):
        """A dropped or renamed key blanks the sidebar row with no error, and
        `size: 0` on a directory would render a folder as an empty file.

        `web-api.md` § 4 (`GET /api/files/list`), `projects.md` § 4: each entry
        carries kind, size (null for a directory) and mtime.
        """
        r = web_client.get(f"/api/files/list?path={picker_root}")
        entries = {e["name"]: e for e in r.get_json()["entries"]}
        # Files report size + finite mtime; dirs report size=null.
        assert entries["water.xyz"]["kind"] == "file"
        assert entries["water.xyz"]["size"] > 0
        assert entries["water.xyz"]["mtime"] > 0
        assert entries["spectrum"]["kind"] == "directory"
        assert entries["spectrum"]["size"] is None

    def test_list_marks_a_project_s_topic_folders(self, web_client, picker_root):
        """The sidebar offering rename on a topic folder -- which orphans
        every calculation under it -- or withholding it from an ordinary
        folder that only shares a topic's name.

        `job-contracts.md` § 2.5, `web-api.md` (`GET /api/files/list`): an
        entry's `topic` is true for a project's topic folder alone -- not for
        a folder at that level that is no topic (an older project's
        `frequency/`), a file named like a topic, a folder deeper down named
        like one, or a project.
        """
        proj = picker_root / "proj"
        for d in ("spectrum", "frequency", "spectrum/transport"):
            (proj / d).mkdir(parents=True)
        (proj / "transport").write_text("a file\n")

        def marks(path):
            r = web_client.get(f"/api/files/list?path={path}")
            return {e["name"]: e["topic"] for e in r.get_json()["entries"]}

        assert marks(proj) == {"spectrum": True, "frequency": False,
                               "transport": False}
        assert marks(proj / "spectrum") == {"transport": False}
        assert marks(picker_root)["proj"] is False

    def test_list_marks_the_projects_at_the_root(self, web_client,
                                                 picker_root):
        """The sidebar offering the tree's own pseudopotential library a
        project's delete -- the person's .psml set one typed name from gone
        (the user's browser walk, 2026-12-16).

        `job-contracts.md` § 2.5, `web-api.md` (`GET /api/files/list`): an
        entry's `project` is true for a project alone, as
        `projects.list_projects` lists them -- one the sidebar made, or any
        folder a person put at the root -- never for the tree's own folders,
        its pseudopotential library and its notebooks, as installation
        makes them, nor a file at the root, nor a folder below it.
        """
        from molbuilder.projects import make_library, write_examples
        made = web_client.post("/api/projects/create", json={"name": "proj"})
        assert made.status_code == 200, made.get_json()
        make_library()
        write_examples()

        def marks(path):
            r = web_client.get(f"/api/files/list?path={path}")
            return {e["name"]: e.get("project")
                    for e in r.get_json()["entries"]}

        assert marks(picker_root) == {
            "proj": True, "spectrum": True, "pseudopotential": False,
            "notebooks": False, "water.xyz": False, "config.json": False,
            "notes.txt": False}
        assert not any(marks(picker_root / "proj").values())

    def test_list_missing_path_400(self, web_client):
        """A `path`-less request answered with a 500, or with a listing of some
        default directory, instead of a named 400.

        `web-api.md` § 1 (status codes): a malformed request is 400 and the
        message names the missing parameter. The refusal comes from the fence
        (`files._resolve_within_roots`, § 2.1) -- its empty-path branch.
        """
        r = web_client.get("/api/files/list")
        assert r.status_code == 400
        assert "missing 'path'" in r.get_json()["error"]

    def test_list_nonexistent_path_404(self, web_client, picker_root):
        """A missing directory answered as a 500 (a server fault) or as a 200
        with an empty list -- the sidebar would show a folder that is not there
        instead of saying it is gone.

        `web-api.md` § 1 status table: 404 is 'no such file / directory'.
        """
        r = web_client.get(
            f"/api/files/list?path={picker_root}/nope_no_such_dir"
        )
        assert r.status_code == 404

    def test_list_file_not_directory_400(self, web_client, picker_root):
        """Pointing `list` at a file answered with a 500 from the OS error, or
        with a one-entry listing, instead of the usage error it is.

        `web-api.md` § 1 status table: a bad request is 400, and 5xx is
        reserved for a server fault.
        """
        # Pointing list at a file (not a dir) is a usage error.
        r = web_client.get(
            f"/api/files/list?path={picker_root}/water.xyz"
        )
        assert r.status_code == 400


# --------------------------------------------------------------------- #
#  /api/files/stat                                                      #
# --------------------------------------------------------------------- #


class TestFilesStat:

    def test_stat_file(self, web_client, picker_root):
        """`stat` losing `kind`, `size` or `mtime` leaves the preview header
        blank and the editor with no mtime to send back as `expected_mtime` --
        which silently disables the lost-update guard on save.

        `web-api.md` § 4 (`GET /api/files/stat`); the save side of that same
        mtime is `test_write_mtime_mismatch_returns_409`.
        """
        r = web_client.get(
            f"/api/files/stat?path={picker_root}/water.xyz"
        )
        assert r.status_code == 200
        j = r.get_json()
        assert j["ok"] is True
        assert j["kind"] == "file"
        assert j["size"] > 0
        assert j["mtime"] > 0

    def test_stat_directory(self, web_client, picker_root):
        """A directory reported as `kind: file`, or with `size: 0` instead of
        null, makes the sidebar offer a preview of a folder.

        `web-api.md` § 4 (`GET /api/files/stat`): the same kind / size
        convention the listing uses.
        """
        r = web_client.get(
            f"/api/files/stat?path={picker_root}/spectrum"
        )
        assert r.status_code == 200
        j = r.get_json()
        assert j["kind"] == "directory"
        assert j["size"] is None

    def test_stat_nonexistent_404(self, web_client, picker_root):
        """A stat of something that is gone answered 200 or 500 rather than 404
        -- the client cannot tell 'deleted' from 'the server broke'.

        `web-api.md` § 1 status table.
        """
        r = web_client.get(
            f"/api/files/stat?path={picker_root}/nope"
        )
        assert r.status_code == 404


# --------------------------------------------------------------------- #
#  /api/files/read                                                      #
# --------------------------------------------------------------------- #


class TestFilesRead:

    def test_read_returns_text(self, web_client, picker_root):
        """`read` reporting a `size` that does not match the text it returned:
        a truncated body reported as whole leaves the viewer believing it holds
        the file when it holds part of it.

        `web-api.md` § 4 (`GET /api/files/read`).
        """
        r = web_client.get(
            f"/api/files/read?path={picker_root}/water.xyz"
        )
        assert r.status_code == 200
        j = r.get_json()
        assert j["ok"] is True
        assert j["text"].startswith("3\nwater")
        assert j["size"] == len(j["text"])

    def test_read_respects_max_bytes_with_413(self, web_client, picker_root):
        """Without the cap, one click on a multi-gigabyte `.DM` pulls it
        through the request thread and into the browser; and a 413 that omits
        the file's real `size` leaves the viewer unable to say how big it is or
        to fall back to `read_range`.

        `web-api.md` § 1 status table (413 = payload too large) and § 1a (the
        three-second rule).
        """
        # File is ~35 bytes; cap at 5 → 413 with the file's actual size.
        r = web_client.get(
            f"/api/files/read?path={picker_root}/water.xyz&max_bytes=5"
        )
        assert r.status_code == 413
        j = r.get_json()
        assert j["ok"] is False
        assert j["size"] > 5

    def test_read_directory_400(self, web_client, picker_root):
        """Reading a directory answered as a 500 from `IsADirectoryError`
        instead of the usage error it is.

        `web-api.md` § 1 status table.
        """
        r = web_client.get(
            f"/api/files/read?path={picker_root}/spectrum"
        )
        assert r.status_code == 400

    def test_read_rejects_invalid_max_bytes(self, web_client, picker_root):
        """A non-integer `max_bytes` reaching `int()` unguarded is a 500 on a
        request the caller merely mistyped.

        `web-api.md` § 1 status table.
        """
        r = web_client.get(
            f"/api/files/read?path={picker_root}/water.xyz"
            f"&max_bytes=not_an_int"
        )
        assert r.status_code == 400

    def test_read_rejects_max_bytes_above_ceiling(self, web_client, picker_root):
        """Without the 16 MB ceiling a caller can name any size and have the
        server read that much into memory inside one request thread -- a denial
        of service from a single URL.

        `web-api.md` § 1a (the three-second rule) and § 2 (the 50 MB global
        upload cap; this is the read-side ceiling).
        """
        # Hard ceiling is 16 MB.
        r = web_client.get(
            f"/api/files/read?path={picker_root}/water.xyz"
            f"&max_bytes=999999999"
        )
        assert r.status_code == 400

    def test_read_non_utf8_400(self, web_client, picker_root):
        """A binary file answered with mojibake, or with a 500 from
        `UnicodeDecodeError`, instead of a refusal that says the file is not
        text -- the viewer would render replacement characters and the user
        would conclude the file is corrupt.

        `web-api.md` § 1 status table; the message must name UTF-8, because
        that message is what the preview shows.
        """
        bad = picker_root / "binary.dat"
        bad.write_bytes(b"\xff\xfe\xfd\xfc not valid utf-8")
        r = web_client.get(f"/api/files/read?path={bad}")
        assert r.status_code == 400
        assert "UTF-8" in r.get_json()["error"]
        # ...AND SAYS SO AS A FLAG the preview's notice reads (`web-api.md`,
        # the files row), never by matching the words above.
        assert r.get_json().get("binary") is True, r.get_json()


# --------------------------------------------------------------------- #
#  /api/files/read_range  (task #119, 2026-06-02)                       #
#                                                                       #
#  Paginated read for the source inspector's virtual-scroll viewer.     #
# --------------------------------------------------------------------- #


class TestFilesReadRange:
    """The range-read endpoint underpins the source inspector's
    arbitrarily-large-text-file viewer.  These tests pin the byte-
    range semantics, the negative-offset "from end" form, UTF-8
    boundary trimming, ``eof`` marker, and the error paths."""

    def test_read_range_default_returns_start_of_file(
            self, web_client, picker_root):
        """No offset / max_bytes -> 256 KB from offset 0.  For the
        water.xyz fixture (35 bytes) that's the whole file + eof
        true."""
        r = web_client.get(
            f"/api/files/read_range?path={picker_root}/water.xyz")
        assert r.status_code == 200
        j = r.get_json()
        assert j["ok"] is True
        assert j["offset"] == 0
        assert j["length"] == j["file_size"]
        assert j["eof"] is True
        assert j["text"].startswith("3\nwater")
        # ITS SIZE IN THE ONE SPELLING OF A SIZE, and the window it read
        # with -- the server's, 256 KiB (`web-api.md`, the files row): what
        # a page pages by, naming no byte count of its own.
        from molbuilder.units import size_words
        assert (j.get("size_words"), j.get("window_bytes")) == (
            size_words(j["file_size"]), 256 * 1024), j

    def test_read_range_explicit_offset_and_max_bytes(
            self, web_client, picker_root):
        """Caller-specified offset returns exactly those bytes."""
        big = picker_root / "big.log"
        big.write_text("".join(f"line {i:04d}\n" for i in range(200)))
        # Each line is 10 bytes; offset=100 starts mid-line-10.
        r = web_client.get(
            f"/api/files/read_range?path={big}&offset=100&max_bytes=80")
        j = r.get_json()
        assert r.status_code == 200
        assert j["offset"] == 100
        assert j["length"] == 80
        # The returned text starts at byte 100 which is the start of
        # line 10 ("line 0010\n" starts at offset 100).
        assert j["text"].startswith("line 0010")
        assert j["eof"] is False

    def test_read_range_eof_true_when_chunk_reaches_end(
            self, web_client, picker_root):
        """A chunk that reaches the end without `eof: true` leaves the viewer's
        paginator asking for the same offset forever.

        `web-api.md` § 4 (`GET /api/files/read_range`, task #119, 2026-06-02).
        """
        small = picker_root / "small.log"
        small.write_text("hello world\n")
        # Request more than file size -> get the whole file, eof.
        r = web_client.get(
            f"/api/files/read_range?path={small}&max_bytes=1000")
        j = r.get_json()
        assert r.status_code == 200
        assert j["eof"] is True
        assert j["text"] == "hello world\n"

    def test_read_range_negative_offset_reads_tail(
            self, web_client, picker_root):
        """``offset=-N`` returns the last N bytes (tail).  Critical
        UX for "show me the END of this 10 MB log without paging
        through it first"."""
        big = picker_root / "tail.log"
        big.write_text("A" * 1000 + "B" * 500)
        r = web_client.get(
            f"/api/files/read_range?path={big}&offset=-500")
        j = r.get_json()
        assert r.status_code == 200
        assert j["offset"] == 1000
        assert j["text"] == "B" * 500
        assert j["eof"] is True

    def test_read_range_negative_offset_clamped_to_zero(
            self, web_client, picker_root):
        """``offset=-99999`` on a 12-byte file becomes offset 0,
        not an error (the caller asked for "more tail than exists"
        which should give them the whole file)."""
        small = picker_root / "tiny.log"
        small.write_text("hello world\n")
        r = web_client.get(
            f"/api/files/read_range?path={small}&offset=-99999")
        j = r.get_json()
        assert r.status_code == 200
        assert j["offset"] == 0
        assert j["text"] == "hello world\n"

    def test_read_range_offset_past_end_returns_400(
            self, web_client, picker_root):
        """An offset past the end answered with an empty 200 would be
        indistinguishable from a legitimate end-of-file read, so a client
        paging a file that was truncated under it loops instead of reporting
        the change.

        `web-api.md` § 4 (`read_range`). The other side of the boundary is
        `test_read_range_offset_at_eof_returns_empty_chunk`: offset ==
        file_size is 200, offset > file_size is 400.
        """
        small = picker_root / "short.log"
        small.write_text("12345")
        r = web_client.get(
            f"/api/files/read_range?path={small}&offset=999")
        assert r.status_code == 400
        body = r.get_json()
        assert "exceeds file size" in body["error"]

    def test_read_range_offset_at_eof_returns_empty_chunk(
            self, web_client, picker_root):
        """``offset == file_size`` is the canonical "I'm at the end"
        request -- returns empty text + eof:true rather than 400,
        so a client paginating doesn't have to special-case the
        terminal request."""
        small = picker_root / "edge.log"
        small.write_text("abc")
        r = web_client.get(
            f"/api/files/read_range?path={small}&offset=3")
        j = r.get_json()
        assert r.status_code == 200
        assert j["offset"] == 3
        assert j["text"] == ""
        assert j["length"] == 0
        assert j["eof"] is True

    def test_read_range_invalid_offset_returns_400(
            self, web_client, picker_root):
        """A non-integer `offset` reaching `int()` unguarded is a 500 on a
        mistyped request.

        `web-api.md` § 1 status table.
        """
        r = web_client.get(
            f"/api/files/read_range?path={picker_root}/water.xyz"
            f"&offset=not_an_int")
        assert r.status_code == 400

    def test_read_range_invalid_max_bytes_returns_400(
            self, web_client, picker_root):
        """The same for `max_bytes`: `read_range` parses two numbers, and a
        guard added to one and not the other is the drift this catches.

        `web-api.md` § 1 status table.
        """
        r = web_client.get(
            f"/api/files/read_range?path={picker_root}/water.xyz"
            f"&max_bytes=zero")
        assert r.status_code == 400

    def test_read_range_max_bytes_above_ceiling_returns_400(
            self, web_client, picker_root):
        """`read_range` is the endpoint a viewer calls in a loop, so an
        unbounded `max_bytes` here is the cheapest way to make the server read
        an arbitrary amount per request.

        `web-api.md` § 1a; mirrors the `read` ceiling pinned by
        `test_read_rejects_max_bytes_above_ceiling`.
        """
        r = web_client.get(
            f"/api/files/read_range?path={picker_root}/water.xyz"
            f"&max_bytes=99999999999")
        assert r.status_code == 400

    def test_read_range_missing_file_404(self, web_client, picker_root):
        """A range read of a file that is gone answered as an empty 200 or a
        500 rather than 404 -- the viewer cannot tell a deleted file from a
        server fault mid-scroll.

        `web-api.md` § 1 status table.
        """
        r = web_client.get(
            f"/api/files/read_range?path={picker_root}/no-such.log")
        assert r.status_code == 404

    def test_read_range_directory_returns_400(self, web_client, picker_root):
        """Ranging over a directory answered as a 500 from the OS error instead
        of a usage 400.

        `web-api.md` § 1 status table.
        """
        d = picker_root / "subdir"
        d.mkdir(exist_ok=True)
        r = web_client.get(f"/api/files/read_range?path={d}")
        assert r.status_code == 400

    def test_read_range_utf8_boundary_trim(self, web_client, picker_root):
        """A byte range that lands mid-codepoint MUST not return
        invalid UTF-8.  Construct a file where byte N is the second
        byte of a 2-byte ``é`` (0xC3 0xA9): a request for the first
        N bytes must trim the incomplete leading byte instead of
        returning a 400 or garbled text."""
        # "abcé" -> "abc" (3 bytes) + "é" (2 bytes) = 5 bytes total.
        path = picker_root / "utf8.log"
        path.write_bytes(b"abc\xc3\xa9")
        # max_bytes=4 lands in the MIDDLE of the é codepoint (byte 4
        # is 0xC3, the first byte of é; the second byte would be at
        # position 5).
        r = web_client.get(
            f"/api/files/read_range?path={path}&max_bytes=4")
        j = r.get_json()
        assert r.status_code == 200
        # The incomplete trailing 0xC3 should have been trimmed.
        assert j["text"] == "abc"
        assert j["length"] == 3
        # eof is False because we trimmed 1 byte off the file's true
        # end (file is 5 bytes; we returned 3).
        assert j["eof"] is False

    def test_read_range_actual_binary_data_returns_400(
            self, web_client, picker_root):
        """A file region that genuinely isn't UTF-8 (not just a
        truncated codepoint at the edge) MUST return 400 with a
        clear message -- ``read_range`` is text-only like ``read``."""
        bad = picker_root / "binary.bin"
        bad.write_bytes(b"\xff\xfe\xfd\xfc")
        r = web_client.get(f"/api/files/read_range?path={bad}&max_bytes=4")
        assert r.status_code == 400
        assert "UTF-8" in r.get_json()["error"]

    def test_read_range_file_size_unchanged_across_calls(
            self, web_client, picker_root):
        """Multiple range reads on the same file must report the
        SAME ``file_size`` -- the client uses it to drive the
        scrollbar / progress indicator."""
        big = picker_root / "stable.log"
        big.write_text("line\n" * 100)
        r1 = web_client.get(
            f"/api/files/read_range?path={big}&offset=0&max_bytes=50")
        r2 = web_client.get(
            f"/api/files/read_range?path={big}&offset=50&max_bytes=50")
        assert r1.get_json()["file_size"] == r2.get_json()["file_size"]
        assert r1.get_json()["file_size"] == 500


# --------------------------------------------------------------------- #
#  Path-traversal defense                                               #
# --------------------------------------------------------------------- #


class TestPathTraversalDefense:
    """The picker must never let a request reach outside the configured
    roots, no matter what path the user supplies.  Two layers of
    defense: raw '..' rejection AND resolved-path-must-be-inside-root.
    """

    def test_dot_dot_in_raw_path_rejected(self, web_client):
        """A raw `..` reaching path resolution. The ones that resolve outside
        are caught by the containment check, but a `..` that cancels back
        INSIDE the root (`<root>/proj/../secret`) resolves to a legal path and
        would be served -- the raw-string refusal is the only thing that stops
        it.

        `web-api.md` § 2.1 (a path from the browser is fenced at the ROUTE).
        This is the DOOR test for `files._resolve_within_roots`.
        """
        # Even before resolution, a path with .. is rejected.  This
        # avoids ambiguity for users who type '..' assuming it would
        # be normalised harmlessly.
        r = web_client.get("/api/files/list?path=../../etc")
        assert r.status_code == 400
        assert ".." in r.get_json()["error"]

    def test_symlink_to_outside_root_rejected(self, web_client, picker_root):
        """The fence resolves symlinks BEFORE it checks containment; reverse
        those two steps and a symlink planted inside `projects/` -- by an
        upload, a shared filesystem, or the user's own `ln -s` -- reads
        anything on the machine while every raw-string check still passes.

        `web-api.md` § 2.1. This is the only test that pins the resolve-then-
        check ORDER.
        """
        # Symlink resolves to /tmp (outside the picker_root tmp).
        # _resolve_within_roots follows symlinks before checking, so
        # the resolved path is what the boundary check sees.
        link = picker_root / "leak"
        link.symlink_to("/etc")
        r = web_client.get(f"/api/files/list?path={link}")
        assert r.status_code == 400
        assert "outside every configured root" in r.get_json()["error"]

    def test_empty_path_400(self, web_client):
        """An empty `path` falling through the fence to `Path('')`, which
        resolves to the process CWD -- the caller would get a listing of
        wherever the server was launched.

        `web-api.md` § 2.1 and § 1 status table.
        """
        r = web_client.get("/api/files/stat?path=")
        assert r.status_code == 400


class TestSidebarPartialAndShim:
    """Every tab includes the persistent Projects sidebar partial, and
    the supporting JS / CSS are reachable."""


    @pytest.mark.parametrize("path", [
        "/molbuilder", "/structure-optimization",
        "/spectrum-calculation", "/transport-calculation",
        "/results"])
    def test_sidebar_included_in_every_tab(self, web_client, picker_root, path):
        """A tab shipped without the sidebar partial has NO way to open a file
        -- the sidebar is the only file-picking door, so the tab is unusable
        and nothing else in the suite would say so.

        `projects.md` § 1 (the one door) and § 4. Parametrized over every
        served tab, so a NEW tab that forgets the include is caught by adding
        one line here.
        """
        r = web_client.get(path)
        assert r.status_code == 200, path
        body = r.get_data(as_text=True)
        # Sidebar partial markup is present.
        assert 'id="projects-sidebar"' in body, path
        assert 'id="ps-breadcrumb"' in body, path
        assert 'id="ps-list"' in body, path
        assert 'id="ps-actions"' in body, path
        # Sidebar JS + CSS included.
        assert "projects-sidebar.js" in body, path
        assert "projects-sidebar.css" in body, path

    @pytest.mark.parametrize("path", [
        "/molbuilder", "/structure-optimization",
        "/spectrum-calculation", "/transport-calculation",
        "/results"])
    def test_sidebar_layout_opt_in_is_server_side(
        self, web_client, picker_root, path,
    ):
        """The shell's layout opt-in arriving from JS instead of the server:
        the first paint uses the pre-shell geometry, so Plotly and 3Dmol
        initialise at the wrong size and stay broken until the user resizes the
        window. This bit users under the since-retired `has-projects-sidebar`
        shim.

        `projects.md` § 4.
        """
        # The app-shell layout opt-in -- ``<body data-sidebars="projects">``
        # -- must be in the SERVER-rendered markup, not added later by the
        # type=module sidebar JS.  page-shell.css keys the whole flex-column
        # shell (nav + [sidebar-rail | content] row) off
        # ``body[data-sidebars]``; if the attribute arrived via JS the first
        # paint would use the pre-shell geometry and layout-sensitive widgets
        # (Plotly, 3Dmol) would init at the wrong size and look broken until a
        # browser resize fixed them.  This bit users at least once under the
        # since-retired ``has-projects-sidebar`` + padding-left shim -- pin the
        # server-side opt-in so the regression can't come back.
        body = web_client.get(path).get_data(as_text=True)
        assert 'data-sidebars="projects"' in body, path

    def test_every_tab_link_is_a_served_route(self, web_client):
        """A tab link pointing at a route the server does not serve -- the user
        clicks a header tab and lands on a 404.

        `tabs.md` (the canonical tab order lives in `web.tabs.TABS`) and
        `web-api.md` § 4. It checks EVERY app-tab link against the served set,
        so it is an artifact lint over the whole class rather than one link --
        the kind `testing.md` § 3b keeps.
        """
        # Every visible app-tab link points at a route we actually serve.
        # Counting tabs would make this test break every time we add or
        # remove a tab, which is the wrong sensitivity.
        import re
        r = web_client.get("/structure-optimization")
        assert r.status_code == 200
        body = r.get_data(as_text=True)
        # Each app-tab link points at one of the served routes.  Pull
        # every href from the app-tab class; assert every value is in
        # the served-routes set.  SERVED is derived from
        # ``molbuilder.web.tabs.TABS`` (the canonical tab order) so
        # adding or reordering a tab is a one-place change in
        # ``tabs.py``; no test edit needed.
        from molbuilder.web.tabs import TABS
        SERVED = {t["path"] for t in TABS}
        hrefs = re.findall(
            r'<a[^>]*href="([^"]+)"[^>]*class="app-tab(?: is-active)?"',
            body,
        )
        assert hrefs, "no app-tab links found"
        for h in hrefs:
            assert h in SERVED, (
                f"app-tab link {h!r} points at an unserved route; "
                f"served routes: {sorted(SERVED)}"
            )


class TestFilesMkdir:
    """POST /api/files/mkdir creates a subdirectory inside an allowed
    root, validated against molbuilder.projects naming rules.

    Depth-aware validation (`projects.validate_folder_name`):
      * directly under projects/   -> none: a project is made whole, by
                                      /api/projects/create
      * under projects/<project>/  -> topic; must be in CANONICAL_TOPICS
      * deeper                     -> calculation / folder; ^[A-Za-z0-9_-]+$
    """

    @staticmethod
    def _topic(web_client, picker_root):
        """A project's topic folder, where a calculation's folder is made --
        the project made as a person makes one, New project's door."""
        r = web_client.post("/api/projects/create", json={"name": "myproj"})
        assert r.status_code == 200, r.get_json()
        return picker_root / "myproj" / "optimization"

    def test_mkdir_creates_subdir_inside_root(self, web_client, picker_root):
        """`mkdir` reporting success without creating the directory, or
        creating it somewhere other than the path it echoes back -- the sidebar
        then navigates to a folder that is not there.

        `web-api.md` § 4 (`POST /api/files/mkdir`); `job-contracts.md` § 2.5
        for the name grammar.
        """
        topic = self._topic(web_client, picker_root)
        r = web_client.post(
            "/api/files/mkdir",
            json={"parent": str(topic), "name": "new_calc"},
        )
        assert r.status_code == 200
        j = r.get_json()
        assert j["ok"] is True
        assert j["path"] == str((topic / "new_calc").resolve())
        assert (topic / "new_calc").is_dir()

    def test_mkdir_refuses_a_project_at_the_root(self, web_client, picker_root):
        """A folder at the projects root is a project, which lays down its
        topic folders (`web/projects.md` § 3: *a new project lays down
        projects/<name>/ with a README and its topic folders*) -- New
        project's door; the sidebar offers no New folder there.  THE SILENT
        FAILURE (to 2.69.13): a bare project with no topics, made by a
        request the page never sends."""
        r = web_client.post(
            "/api/files/mkdir",
            json={"parent": str(picker_root), "name": "new_project"},
        )
        assert r.status_code == 400
        assert "use New project" in r.get_json()["error"]
        assert not (picker_root / "new_project").exists()

    def test_mkdir_rejects_bad_name_at_calculation_level(self, web_client,
                                                         picker_root):
        """A calculation's folder with a space or a dot in its name breaks
        SIESTA's basename-based file discovery downstream -- the run fails much
        later, inside the engine, with nothing pointing back at the folder
        name.

        `job-contracts.md` § 2.5 (each path segment matches `[A-Za-z0-9_-]+`);
        `projects.validate_folder_name` is the door.
        """
        topic = self._topic(web_client, picker_root)
        r = web_client.post(
            "/api/files/mkdir",
            json={"parent": str(topic), "name": "bad name"},
        )
        assert r.status_code == 400
        assert "outside [A-Za-z0-9_-]" in r.get_json()["error"]
        assert not (topic / "bad name").exists()

    def test_mkdir_rejects_non_canonical_topic_at_topic_depth(
        self, web_client, picker_root,
    ):
        """An ad-hoc topic at depth 2 fragments the project tree: `Raman/`
        beside `spectrum/` means the 'same analysis across structures'
        comparison no longer finds anything.

        `job-contracts.md` § 2.5 (the fixed topic vocabulary).
        """
        # A project made as a person makes one, then a non-canonical topic
        # asked for beside its topics.
        assert web_client.post("/api/projects/create",
                               json={"name": "myproj"}).status_code == 200
        r = web_client.post(
            "/api/files/mkdir",
            json={
                "parent": str(picker_root / "myproj"),
                "name": "Raman",   # not in CANONICAL_TOPICS
            },
        )
        assert r.status_code == 400
        body = r.get_json()
        # ASSERT THE VOCABULARY, NOT A COUNT: what a person needs from the
        # refusal is the list they may pick from.
        from molbuilder.projects import CANONICAL_TOPICS
        assert "not one of the canonical topics" in body["error"]
        for _t in CANONICAL_TOPICS:
            assert _t in body["error"], f"the refusal omits {_t!r}"
        assert not (picker_root / "myproj" / "Raman").exists()

    def test_mkdir_accepts_canonical_topic_at_topic_depth(
        self, web_client, picker_root,
    ):
        """The other half: a depth-2 check that refused everything would make
        the canonical layout uncreatable through the UI, and only a positive
        case separates an over-tight guard from a correct one.

        `job-contracts.md` § 2.5.  The project is made as a person makes one
        and its `spectrum/` deleted as the sidebar's topic kebab deletes it
        (`force`), as an older project may lack a topic.
        """
        assert web_client.post("/api/projects/create",
                               json={"name": "myproj"}).status_code == 200
        gone = web_client.delete("/api/files/delete", json={
            "path": str(picker_root / "myproj" / "spectrum"),
            "recursive": True, "force": True})
        assert gone.status_code == 200, gone.get_json()
        r = web_client.post(
            "/api/files/mkdir",
            json={
                "parent": str(picker_root / "myproj"),
                "name": "spectrum",   # in CANONICAL_TOPICS
            },
        )
        assert r.status_code == 200
        assert (picker_root / "myproj" / "spectrum").is_dir()

    def test_mkdir_409_when_already_exists(self, web_client, picker_root):
        """A second `mkdir` on an existing folder answered 200 -- the sidebar
        reports a folder created when it merely found one, so a user who
        retypes an existing project name believes they made a new one.

        `web-api.md` § 1 status table (409 = the destination exists).
        """
        topic = self._topic(web_client, picker_root)
        (topic / "preexisting").mkdir()
        r = web_client.post(
            "/api/files/mkdir",
            json={"parent": str(topic), "name": "preexisting"},
        )
        assert r.status_code == 409
        assert "already exists" in r.get_json()["error"]

    def test_mkdir_400_for_missing_name(self, web_client, picker_root):
        """A `name`-less request creating something anyway -- an empty segment,
        or the parent itself -- instead of a named 400.

        `web-api.md` § 1 status table.
        """
        r = web_client.post(
            "/api/files/mkdir", json={"parent": str(picker_root)},
        )
        assert r.status_code == 400
        assert "missing 'name'" in r.get_json()["error"]

    def test_mkdir_400_for_dot_dot_in_parent(self, web_client, picker_root):
        """A raw `..` in `parent` reaching resolution.

        `web-api.md` § 2.1.
        """
        r = web_client.post(
            "/api/files/mkdir",
            json={"parent": str(picker_root) + "/..",
                  "name": "anything"},
        )
        assert r.status_code == 400
        assert ".." in r.get_json()["error"]

    def test_mkdir_400_for_parent_not_a_directory(self, web_client, picker_root):
        """A parent that is a regular file answered as a 500 from the OS error
        rather than the usage 400 it is.

        `web-api.md` § 1 status table.
        """
        # parent points at a regular file -> 400.
        r = web_client.post(
            "/api/files/mkdir",
            json={"parent": str(picker_root / "water.xyz"),
                  "name": "child"},
        )
        assert r.status_code == 400
        assert "not a directory" in r.get_json()["error"]


class TestProjectsCreate:
    """POST /api/projects/create bootstraps projects/<name>/ with every
    CANONICAL_TOPICS subdir.  Strict conflict: 409 if the name exists.
    Atomic: any subdir failure rolls back the whole project tree."""

    def test_create_project_bootstraps_full_skeleton(self, web_client, picker_root):
        """A project created with a partial tree: the user picks `spectrum` in
        a later tab and it is not there, with nothing saying why.

        `job-contracts.md` § 2.5 (the project tree and its topics). This test
        loops over `CANONICAL_TOPICS` itself, so it proves the ROUTE builds
        what the tuple says -- never what the tuple should contain; the two
        tests below pin the contents.
        """
        r = web_client.post("/api/projects/create", json={"name": "myproj"})
        assert r.status_code == 200
        j = r.get_json()
        assert j["ok"] is True
        assert j["path"] == str((picker_root / "myproj").resolve())
        # Every canonical subdir is created on disk.
        from molbuilder.projects import CANONICAL_TOPICS
        for topic in CANONICAL_TOPICS:
            assert (picker_root / "myproj" / topic).is_dir(), topic
        # Response carries the subdir list verbatim for the UI.
        assert j["subdirs"] == list(CANONICAL_TOPICS)

    def test_a_project_s_topics_are_the_storage_the_kinds_and_user(
        self, web_client, picker_root,
    ):
        """A topic dropping out of a new project -- which the test above
        cannot catch, because it reads the same tuple it checks: without
        `structure/` an uploaded geometry has nowhere to land, without a
        kind's topic its calculations have no folder -- or a folder for work
        molbuilder has no kind for (`frequency/`, `scan/`).

        `job-contracts.md` § 2.5: the storage topics, each kind's topic in
        the kind table's order, then `user`.
        """
        from molbuilder.kind_table import kind, kinds
        r = web_client.post("/api/projects/create", json={"name": "by_kind"})
        assert r.status_code == 200
        topics = ["structure", "pseudopotential",
                  *dict.fromkeys(kind(k).topic for k in kinds()), "user"]
        assert r.get_json()["subdirs"] == topics
        made = picker_root / "by_kind"
        assert sorted(p.name for p in made.iterdir() if p.is_dir()) \
            == sorted(topics)

    def test_create_includes_user_freeform_topic(self, web_client, picker_root):
        """`user/` disappearing, or the depth rule tightening so nothing may be
        created inside it -- the user loses the one place in the tree with no
        layout of molbuilder's.

        `job-contracts.md` § 2.5 (`user` is free-form: a workspace with no
        molbuilder layout inside it, its folders named as every folder is).
        The second half proves the topic vocabulary binds at depth 1 ONLY --
        `free_subdir` is legal inside `user/` and would be refused as a
        topic.
        """
        # 'user' lands at depth 1 alongside the other canonical topics.
        # Free-form: any subdir name (regex-valid) is accepted inside.
        r = web_client.post("/api/projects/create", json={"name": "with_user"})
        assert r.status_code == 200
        user_dir = picker_root / "with_user" / "user"
        assert user_dir.is_dir()
        # Verify it's reachable via /api/files/mkdir for an arbitrary
        # name (free-form at depth 2; "free_subdir" passes the regex
        # but is NOT in CANONICAL_TOPICS -- which would have rejected
        # it at depth 1).
        r2 = web_client.post(
            "/api/files/mkdir",
            json={"parent": str(user_dir), "name": "free_subdir"},
        )
        assert r2.status_code == 200
        assert (user_dir / "free_subdir").is_dir()

    def test_create_writes_readme_in_every_subdir(self, web_client, picker_root):
        """A topic added to the tuple without its README leaves a new user in
        an empty folder with no idea what belongs there; a project README that
        stops naming a topic hides that topic entirely.

        `job-contracts.md` § 2.5. The loop is over `CANONICAL_TOPICS`, so a
        topic added later is covered without a test edit.
        """
        # Each canonical subdir gets a small README.md describing its
        # purpose -- this is the "teaching" hint a new user sees when
        # navigating the tree.
        from molbuilder.projects import CANONICAL_TOPICS
        web_client.post("/api/projects/create", json={"name": "readme_proj"})
        proj = picker_root / "readme_proj"
        # Project-level README (mentions every canonical topic).
        root_readme = (proj / "README.md").read_text()
        for t in CANONICAL_TOPICS:
            assert t in root_readme, t
        # Per-subdir READMEs (the heading should mention the topic name).
        for t in CANONICAL_TOPICS:
            content = (proj / t / "README.md").read_text()
            assert content.startswith(f"# {t}/"), t

    def test_create_returns_409_on_name_conflict(self, web_client, picker_root):
        """A second create over an existing project rebuilding the skeleton on
        top of it: READMEs rewritten and -- if the bootstrap ever gained a
        clean step -- real results destroyed by a name collision.

        `web-api.md` § 1 status table (409). The last assertion is the load-
        bearing one: the refusal is detection-only and the existing tree is
        untouched.
        """
        # First create succeeds.
        web_client.post("/api/projects/create", json={"name": "dup"})
        # Second create returns 409 with a clear message.
        r = web_client.post("/api/projects/create", json={"name": "dup"})
        assert r.status_code == 409
        body = r.get_json()
        assert body["ok"] is False
        assert "already exists" in body["error"]
        # The original project tree is untouched -- the 409 is detection-
        # only, no destructive side-effect.
        assert (picker_root / "dup" / "structure").is_dir()

    def test_create_409_when_project_dir_exists_from_hand(
        self, web_client, picker_root,
    ):
        """A conflict check that consulted its own bookkeeping instead of the
        filesystem: a directory the user made in a shell would be
        indistinguishable from free space, and create would write into it.

        `web-api.md` § 1 status table.
        """
        # Same 409 path applies when the dir already exists outside
        # the /api/projects/create flow (e.g., user mkdir'd by hand).
        (picker_root / "handmade").mkdir()
        r = web_client.post("/api/projects/create", json={"name": "handmade"})
        assert r.status_code == 409

    def test_create_400_on_invalid_name(self, web_client, picker_root):
        """A project name carrying a space, a dot or a slash. The slash is the
        dangerous one: `my/proj` would create a nested path from a single
        field.

        `job-contracts.md` § 2.5 (`[A-Za-z0-9_-]+` per segment).
        """
        # validate_name regex: ^[A-Za-z0-9_-]+$ -- reject spaces, dots.
        for bad in ["my project", "my.proj", "my/proj", "weird*name", ""]:
            r = web_client.post("/api/projects/create", json={"name": bad})
            assert r.status_code == 400, bad

    def test_create_400_when_name_missing(self, web_client, picker_root):
        """A nameless create answered by making something -- a directory named
        after the empty string, or the root itself treated as the target.

        `web-api.md` § 1 status table.
        """
        r = web_client.post("/api/projects/create", json={})
        assert r.status_code == 400
        assert "missing 'name'" in r.get_json()["error"]


class TestFilesWrite:
    """POST /api/files/write is the editor's Save: ``expected_mtime``, the
    file's mtime as read, its one conflict rule (409 on a mismatch, the one
    "already here" 409 for an existing file written with none).

    All cases gated by the same path-validation as the other
    endpoints + a depth >= 1 rule (no writing directly into the
    picker root)."""

    def test_write_happy_path_creates_file(self, web_client, picker_root):
        """`write` reporting success without the bytes landing, or landing
        somewhere other than the path it echoes -- the tab says 'saved' and the
        file is not there.

        `web-api.md` § 4 (`POST /api/files/write`), `projects.md` § 3 (the
        server writes; the browser never does). The returned `mtime` is what
        the caller sends back as `expected_mtime` on the next save.
        """
        sub = picker_root / "myproj" / "topic_a"
        sub.mkdir(parents=True)
        target = str(sub / "out.txt")
        r = web_client.post("/api/files/write",
                            json={"path": target, "text": "hello world\n"})
        assert r.status_code == 200
        j = r.get_json()
        assert j["ok"] is True
        assert j["path"] == target
        assert j["size"] > 0
        assert j["mtime"] > 0
        assert (sub / "out.txt").read_text() == "hello world\n"

    def test_write_409_on_an_existing_file_written_with_no_mtime(
        self, web_client, picker_root,
    ):
        """A write that clobbers a file it never read: a Save with no mtime
        silently replaces a file the user had already edited.

        `web-api.md` § 1 status table (409) and `projects.md` § 4.1. The final
        assertion is the one that matters -- the refusal must not touch the
        file.
        """
        sub = picker_root / "myproj" / "topic_a"
        sub.mkdir(parents=True)
        (sub / "out.txt").write_text("original")
        target = str(sub / "out.txt")
        r = web_client.post("/api/files/write",
                            json={"path": target, "text": "replacement"})
        assert r.status_code == 409
        body = r.get_json()
        # THE ONE ANSWER every write door gives (`web-api.md` § 1, 409).
        assert (body["ok"], body["needsOverwrite"], body["replaces"]) == (
            False, True, ["out.txt"]), body
        # File is untouched -- conflict is detection-only.
        assert (sub / "out.txt").read_text() == "original"

    def test_write_mtime_mismatch_returns_409(self, web_client, picker_root):
        """The lost update: two tabs open the same file, both save, and the
        second overwrites the first with no sign anything happened. The
        response must also carry `actual_mtime`, or the editor cannot offer a
        reload.

        `web-api.md` § 1 status table (409); the read side of the mtime is
        `test_stat_file`.
        """
        # Edit-and-save flow: write with a wrong expected_mtime.
        sub = picker_root / "myproj" / "topic_a"
        sub.mkdir(parents=True)
        (sub / "out.txt").write_text("original")
        target = str(sub / "out.txt")
        r = web_client.post("/api/files/write",
                            json={"path": target, "text": "edit",
                           "expected_mtime": 1.0})  # not the real mtime
        assert r.status_code == 409
        body = r.get_json()
        assert body["ok"] is False
        assert "modified since" in body["error"]
        assert "actual_mtime" in body
        # Original content preserved.
        assert (sub / "out.txt").read_text() == "original"

    def test_write_mtime_match_succeeds(self, web_client, picker_root):
        """A guard that refuses even when the file has NOT changed makes
        editing impossible -- every save 409s. Only a positive case separates a
        correct comparison from a broken one.

        `web-api.md` § 4 (`POST /api/files/write`, `expected_mtime`).
        """
        sub = picker_root / "myproj" / "topic_a"
        sub.mkdir(parents=True)
        f = sub / "out.txt"
        f.write_text("original")
        target = str(f)
        mtime = f.stat().st_mtime
        r = web_client.post("/api/files/write",
                            json={"path": target, "text": "edit",
                           "expected_mtime": mtime})
        assert r.status_code == 200
        assert f.read_text() == "edit"

    def test_write_at_root_depth_rejected(self, web_client, picker_root):
        """Files written straight into `projects/`, where the sidebar shows
        projects: a loose `.xyz` at that level looks like a project and is not
        one.

        `job-contracts.md` § 2.5 (three levels: project / topic / calculation).
        """
        # Cannot write directly into projects/ root; depth >= 1
        # required.  Keeps the root clean (only project dirs there).
        target = str(picker_root / "orphan.txt")
        r = web_client.post("/api/files/write",
                            json={"path": target, "text": "x"})
        assert r.status_code == 400
        assert "cannot place a file directly in the projects root" in (
            r.get_json()["error"])
        assert not (picker_root / "orphan.txt").exists()

    def test_write_dot_dot_rejected(self, web_client, picker_root):
        """The `..` that CANCELS. `<root>/proj/../outside` resolves to
        `<root>/outside`, which is INSIDE the root, so the containment check
        passes it; only the raw-string refusal stops the write from landing
        outside the folder the user is looking at.

        `web-api.md` § 2.1. This is the one per-route `..` test whose case is
        not already covered by its outside-root sibling.
        """
        r = web_client.post("/api/files/write",
                            json={"path": str(picker_root) + "/proj/../outside",
                           "text": "x"})
        assert r.status_code == 400
        assert ".." in r.get_json()["error"]

    def test_write_missing_parent_dir(self, web_client, picker_root):
        """A save into a folder that does not exist answered by creating the
        whole chain -- a typo in a path silently makes a tree -- or by a 500
        from the OS error.

        `web-api.md` § 1 status table -- 404, no such directory, the one
        must-exist answer (`files._existing`); `mkdir` is the route that
        creates directories.
        """
        sub = picker_root / "myproj"
        sub.mkdir()
        target = str(sub / "no" / "such" / "dir" / "file.txt")
        r = web_client.post("/api/files/write",
                            json={"path": target, "text": "x"})
        assert r.status_code == 404
        assert "path does not exist" in r.get_json()["error"]

    def test_write_rejects_non_string_text(self, web_client, picker_root):
        """A JSON number or object in `text` reaching the writer: either a 500
        mid-write, or a file containing Python's repr of the object.

        `web-api.md` § 1 (the request envelope is strict where a file is
        written).
        """
        sub = picker_root / "myproj" / "topic_a"
        sub.mkdir(parents=True)
        r = web_client.post("/api/files/write",
                            json={"path": str(sub / "out.txt"), "text": 42})
        assert r.status_code == 400
        assert "string" in r.get_json()["error"]


# --------------------------------------------------------------------- #
#  Sidecar-pairing helpers                                              #
# --------------------------------------------------------------------- #


#: A PDB a person brings in from another program (`tests/data`, conftest's
#: ``data_dir``).
_A_PDB = "multi_chain_well_formed.pdb"


def _seed_paired(picker_root: Path, dirname: str = "",
                 stem: str = "water") -> tuple[Path, Path]:
    """A structure's pair on disk, written through the codec as a save writes
    it.  Returns (structure_path, sidecar_path).  Used by the rename / move /
    copy sidecar-pairing tests."""
    import numpy as np
    from molbuilder.sidecars import molstruct
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec
    parent = picker_root / dirname if dirname else picker_root
    struct = StructureCodec().write(
        Structure(elements=["O", "H", "H"],
                  positions=np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0],
                                      [-0.24, 0.93, 0.0]]),
                  title="water", regions={"L-electrode": [0]}),
        parent / f"{stem}.xyz")
    sidecar = molstruct.sidecar_path_for(struct)
    return struct, sidecar


# --------------------------------------------------------------------- #
#  DELETE /api/files/delete  (sidecar pairing)                          #
# --------------------------------------------------------------------- #


class TestFilesDeleteSidecarPairing:
    """2026-07: deleting a .xyz file MUST also remove its paired
    .molstruct.json -- the mirror of the rename/move/copy pairing -- else
    the sidecar orphans (labels/cell of a file that no longer exists)."""

    def _delete(self, web_client, path: Path, **body):
        return web_client.delete(
            "/api/files/delete",
            json={"path": str(path), **body},
        )

    def test_xyz_delete_removes_sidecar(self, web_client, picker_root):
        """Deleting `water.xyz` and leaving `water.molstruct.json` behind: the
        orphan then pairs with the NEXT file that takes the name, handing a
        different structure someone else's region labels and frozen atoms.

        `projects.md` § 4.1 and `model/structure.md` § 2.4 (a structure and its
        sidecar move as one). Measured 2026-07 -- delete was the one operation
        that had not been paired.
        """
        struct, sidecar = _seed_paired(picker_root, stem="water")
        assert struct.exists() and sidecar.exists()
        r = self._delete(web_client, struct)
        assert r.status_code == 200, r.get_data(as_text=True)
        j = r.get_json()
        assert j["ok"] is True
        assert not struct.exists()
        assert not sidecar.exists()          # the fix: no orphaned sidecar
        assert j["sidecar_removed"] == str(sidecar)

    def test_a_pdb_is_deleted_alone(self, web_client, picker_root, data_dir):
        """`model/structure.md` § 2.4: a `.pdb` is read, never written, and
        holds no sidecar -- the one beside it is its `.xyz`'s.  THE SILENT
        FAILURE: deleting a person's `.pdb` takes the saved pair's sidecar
        with it, and the `.xyz` loses its labels."""
        struct, sidecar = _seed_paired(picker_root, stem="prot")
        pdb = picker_root / "prot.pdb"
        pdb.write_text((data_dir / _A_PDB).read_text())  # a person's, copied in
        r = self._delete(web_client, pdb)
        assert r.status_code == 200, r.get_json()
        assert r.get_json()["sidecar_removed"] is None
        assert not pdb.exists()
        assert struct.exists() and sidecar.exists()

    def test_delete_without_sidecar_is_fine(self, web_client, picker_root):
        """The pairing branch turning a plain delete into a 404 or a 500 when
        there is no sidecar -- the common case broken by the code that handles
        the rare one. `sidecar_removed: null` is what the sidebar reports.

        `projects.md` § 4.1.
        """
        struct = picker_root / "lonely.xyz"
        struct.write_text("1\nx\nH 0 0 0\n")
        r = self._delete(web_client, struct)
        assert r.status_code == 200
        assert r.get_json()["sidecar_removed"] is None
        assert not struct.exists()

    def test_deleting_the_sidecar_directly_is_single_file(self, web_client, picker_root):
        """Deleting a sidecar taking its structure with it: the user asked to
        drop the labels and loses the geometry.

        `projects.md` § 4.1 -- pairing triggers on the STRUCTURE file only, so
        naming the sidecar is a single-file operation, matching rename.
        """
        # Deleting the .molstruct.json itself leaves the .xyz untouched (a
        # single-file op, matching rename's "sidecar renamed directly" rule).
        struct, sidecar = _seed_paired(picker_root, stem="water")
        r = self._delete(web_client, sidecar)
        assert r.status_code == 200
        assert r.get_json()["sidecar_removed"] is None
        assert not sidecar.exists()
        assert struct.exists()


# --------------------------------------------------------------------- #
#  POST /api/files/rename  (sidecar pairing)                            #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("folder, made_by, new_name, refused", [
    # A project and a calculation's folder renamed take the name one made
    # there takes (`job-contracts.md` § 2.5; `project-layout.md` § 7,
    # invariant 1).  PREVENTS (to 2.69.13): a renamed folder the project
    # list then skips.
    ("old_proj", "New project", "my proj", "outside [A-Za-z0-9_-]"),
    ("old_proj/optimization/old_calc", "New folder", "my calc",
     "outside [A-Za-z0-9_-]"),
    # A folder at the topic level that is no topic -- an older project's
    # `frequency/` -- is an ordinary folder, renamed like any other (§ 2.5):
    # only a NEW one there takes a topic's name; an ordinary name it takes.
    ("old_proj/frequency", "an older molbuilder", "frequency2", None),
    ("old_proj/frequency", "an older molbuilder", "freq uency",
     "outside [A-Za-z0-9_-]"),
], ids=["a project", "a calculation's folder",
        "an ordinary folder at the topic level",
        "an ordinary folder at the topic level, a name no folder takes"])
def test_a_folder_renamed_takes_its_depths_name(web_client, picker_root, folder,
                                                made_by, new_name, refused):
    """`projects.validate_folder_name`, the rule a folder made at that depth
    is held to, asked of a folder renamed there -- each folder made as it
    comes to be (``made_by``): a project by New project, a calculation's
    folder by New folder in its topic, an older project's folder as an
    older molbuilder left it, by hand."""
    r = web_client.post("/api/projects/create", json={"name": "old_proj"})
    assert r.status_code == 200, r.get_json()
    folder = picker_root / folder
    if made_by == "New folder":
        r = web_client.post("/api/files/mkdir", json={"parent": str(folder.parent),
                                                      "name": folder.name})
        assert r.status_code == 200, r.get_json()
    elif made_by == "an older molbuilder":
        folder.mkdir()
    r = web_client.post("/api/files/rename",
                        json={"path": str(folder), "new_name": new_name})
    if refused:
        assert r.status_code == 400 and refused in r.get_json()["error"], (
            r.get_json())
        assert folder.is_dir()
    else:
        assert r.status_code == 200, r.get_json()
        assert (folder.parent / new_name).is_dir()


def test_a_file_renamed_under_any_name_is_still_saved(web_client, picker_root):
    """`web/projects.md` § 4.1: a rename keeps any name without a separator
    (the user, 2026-11-09), and a file so named is written under its own
    name -- the strict rule is for a name a door creates.  The silent
    failure (F12's review, R2-9 #5): `my notes.txt`, renamed, was refused
    by every Save of it from the preview."""
    r = web_client.post("/api/projects/create", json={"name": "proj"})
    assert r.status_code == 200, r.get_json()
    note = picker_root / "proj" / "notes.txt"
    r = web_client.post("/api/files/write", json={"path": str(note),
                                                  "text": "a note\n"})
    assert r.status_code == 200, r.get_json()
    r = web_client.post("/api/files/rename",
                        json={"path": str(note), "new_name": "my notes.txt"})
    assert r.status_code == 200, r.get_json()
    renamed = note.parent / "my notes.txt"
    r = web_client.post("/api/files/write", json={
        "path": str(renamed), "text": "saved again\n",
        "expected_mtime": renamed.stat().st_mtime})
    assert r.status_code == 200, r.get_json()
    assert renamed.read_text() == "saved again\n"


@pytest.mark.parametrize("route, body, refused", [
    ("/api/files/write", lambda d: {"path": str(d / "my new notes.txt"),
                                    "text": "x\n"}, "unsupported characters"),
    ("/api/files/rename", lambda d: {"path": str(d / "notes.txt"),
                                     "new_name": "a/b.txt"}, "a name alone"),
], ids=["a new file takes the strict name", "a rename takes no separator"])
def test_a_name_a_door_may_not_give(web_client, picker_root, route, body, refused):
    """The rules' other halves (`web/projects.md` § 4.1): a name a door
    creates holds to the strict rule, and a rename keeps the file in its
    folder."""
    r = web_client.post("/api/projects/create", json={"name": "proj"})
    assert r.status_code == 200, r.get_json()
    folder = picker_root / "proj"
    r = web_client.post("/api/files/write", json={"path": str(folder / "notes.txt"),
                                                  "text": "a note\n"})
    assert r.status_code == 200, r.get_json()
    r = web_client.post(route, json=body(folder))
    assert r.status_code == 400 and refused in r.get_json()["error"], (
        r.get_json())


def _a_structure():
    """A structure as the page's save sends one, through the one builder
    (`tests/support/envelope.py`)."""
    from support.envelope import envelope
    return envelope(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])


@pytest.mark.parametrize("route, body", [
    ("/api/structure/save",
     lambda root: {"path": str(root / "y.xyz"), "structure": _a_structure()}),
    ("/api/spectra/frameset",
     lambda root: {"path": str(root / "proj" / "run" / "w.spectra.json"),
                   "mode": 1, "out": str(root / "y.xyz")}),
], ids=["the structure save", "the frame-set write"])
def test_a_door_beside_this_layer_writes_where_a_file_may_be(
        web_client, picker_root, route, body):
    """THE ONE WRITE-PATH CHECK (`files._writable`), asked by every door
    that writes a file a person names -- the upload and the write here, and
    beside them the structure save and the frame-set write: none writes
    straight into the projects root.  THE SILENT FAILURE (to 2.69.14): the
    structure save and the frame-set write asked the fence alone, so a
    pair landed at the root."""
    r = web_client.post(route, json=body(picker_root))
    assert r.status_code == 400, r.get_json()
    assert "cannot place a file directly in the projects root" in (
        r.get_json()["error"]), r.get_json()
    assert not (picker_root / "y.xyz").exists()


class TestFilesRenameSidecarPairing:
    """2026-06-12: rename of a .xyz file MUST move its paired
    .molstruct.json sidecar to match the new stem -- otherwise the
    sidecar orphans (load can't find it; user's labels silently
    disappear).  See web/projects.md § Rename + the
    file-tree-ops contract there."""

    def _rename(self, web_client, path: Path, new_name: str):
        return web_client.post(
            "/api/files/rename",
            json={"path": str(path), "new_name": new_name},
        )

    def test_xyz_rename_takes_sidecar(self, web_client, picker_root):
        """Renaming `water.xyz` to `bridge.xyz` and orphaning
        `water.molstruct.json`: the next load finds no sidecar and the user's
        regions, frozen atoms and cell disappear with no error.

        `projects.md` § 4.1 and `model/structure.md` § 2.4. Measured
        2026-06-12. The payload assertion matters too -- the sidecar must be
        MOVED, not regenerated.
        """
        struct, sidecar = _seed_paired(picker_root, stem="water")
        r = self._rename(web_client, struct, "bridge.xyz")
        assert r.status_code == 200, r.get_data(as_text=True)
        assert r.get_json()["ok"] is True
        # Source pair gone; destination pair exists with same payload.
        assert not struct.exists()
        assert not sidecar.exists()
        new_struct  = picker_root / "bridge.xyz"
        new_sidecar = picker_root / "bridge.molstruct.json"
        assert new_struct.exists()
        assert new_sidecar.exists()
        # The renamed pair opens through the one door, its labels with it.
        from molbuilder.workingcopy_structure import StructureCodec
        assert StructureCodec().load(new_struct).labels() == {
            "L-electrode": [0]}

    def test_a_pdb_is_renamed_alone(self, web_client, picker_root, data_dir):
        """`model/structure.md` § 2.4: a `.pdb` holds no sidecar -- the one
        beside it is its `.xyz`'s.  THE SILENT FAILURE: renaming a person's
        `.pdb` carries the saved pair's sidecar off under the new name."""
        struct, sidecar = _seed_paired(picker_root, stem="prot")
        pdb = picker_root / "prot.pdb"
        pdb.write_text((data_dir / _A_PDB).read_text())  # a person's, copied in
        r = self._rename(web_client, pdb, "protein.pdb")
        assert r.status_code == 200, r.get_json()
        assert (picker_root / "protein.pdb").exists()
        assert struct.exists() and sidecar.exists()
        assert not (picker_root / "protein.molstruct.json").exists()

    def test_rename_without_sidecar_still_works(self, web_client, picker_root):
        """A .xyz with NO paired sidecar renames cleanly (no spurious
        404 from the sidecar branch)."""
        struct = picker_root / "lone.xyz"
        struct.write_text("1\nx\nH 0 0 0\n")
        assert not (picker_root / "lone.molstruct.json").exists()
        r = self._rename(web_client, struct, "renamed.xyz")
        assert r.status_code == 200
        assert (picker_root / "renamed.xyz").exists()

    def test_rename_refuses_when_dst_sidecar_exists(
            self, web_client, picker_root):
        """If a sidecar already lives at the destination stem, the
        rename refuses BEFORE touching either file.  Without this
        guard, the structure rename would succeed and then the
        sidecar rename would fail mid-way."""
        struct, _ = _seed_paired(picker_root, stem="water")
        # Pre-existing sidecar at the destination stem (no matching
        # structure yet -- a stale orphan).
        (picker_root / "bridge.molstruct.json").write_text("{}")
        r = self._rename(web_client, struct, "bridge.xyz")
        assert r.status_code == 409
        assert "sidecar already exists" in r.get_json()["error"]
        # Source pair untouched.
        assert struct.exists()
        assert (picker_root / "water.molstruct.json").exists()

    def test_rename_json_sidecar_directly_no_pairing(
            self, web_client, picker_root):
        """Renaming a .molstruct.json directly is a single-file
        op (pairing only triggers on structure files).  The user
        is on their own for sidecar orphans."""
        _, sidecar = _seed_paired(picker_root, stem="water")
        r = self._rename(web_client, sidecar, "other.molstruct.json")
        assert r.status_code == 200
        assert not sidecar.exists()
        assert (picker_root / "other.molstruct.json").exists()
        # Structure file untouched (correctly orphaned by the
        # direct rename -- user's choice).
        assert (picker_root / "water.xyz").exists()


# --------------------------------------------------------------------- #
#  POST /api/files/move                                                 #
# --------------------------------------------------------------------- #


class TestFilesMove:
    """Move a file from one allowed-root directory to another.  Same
    sidecar-pairing + atomic-no-overwrite contract as rename."""

    def _move(self, web_client, path: Path, dest_dir: Path, new_name=None):
        body = {"path": str(path), "dest_dir": str(dest_dir)}
        if new_name is not None:
            body["new_name"] = new_name
        return web_client.post("/api/files/move", json=body)

    def test_move_file_to_new_dir(self, web_client, picker_root):
        """A move that copies without removing the source, or removes without
        landing the destination: the first silently duplicates results, the
        second loses them.

        `web-api.md` § 4 (`POST /api/files/move`).
        """
        src = picker_root / "config.json"   # seeded by fixture
        dst_dir = picker_root / "spectrum"  # seeded by fixture
        r = self._move(web_client, src, dst_dir)
        assert r.status_code == 200, r.get_data(as_text=True)
        assert r.get_json()["ok"] is True
        assert not src.exists()
        assert (dst_dir / "config.json").exists()

    def test_move_with_rename(self, web_client, picker_root):
        """`new_name` ignored on a move: the file lands under its old name, so
        a move-and-rename that was meant to avoid a collision creates one.

        `web-api.md` § 4 (`POST /api/files/move`).
        """
        src = picker_root / "config.json"
        dst_dir = picker_root / "spectrum"
        r = self._move(web_client, src, dst_dir, new_name="renamed.json")
        assert r.status_code == 200
        assert (dst_dir / "renamed.json").exists()

    def test_move_xyz_takes_sidecar(self, web_client, picker_root):
        """Moving a structure out from under its sidecar -- the same orphaning
        as rename, on the path that crosses directories.

        `projects.md` § 4.1, `model/structure.md` § 2.4.
        """
        struct, sidecar = _seed_paired(picker_root, stem="water")
        dst_dir = picker_root / "structures"
        dst_dir.mkdir()
        r = self._move(web_client, struct, dst_dir)
        assert r.status_code == 200
        assert not struct.exists()
        assert not sidecar.exists()
        assert (dst_dir / "water.xyz").exists()
        assert (dst_dir / "water.molstruct.json").exists()

    def test_move_xyz_with_rename_takes_sidecar(self, web_client, picker_root):
        """Move-and-rename pairs the sidecar to the NEW stem at the
        new directory."""
        struct, sidecar = _seed_paired(picker_root, stem="water")
        dst_dir = picker_root / "structures"
        dst_dir.mkdir()
        r = self._move(web_client, struct, dst_dir, new_name="renamed.xyz")
        assert r.status_code == 200
        assert (dst_dir / "renamed.xyz").exists()
        assert (dst_dir / "renamed.molstruct.json").exists()
        # Sidecar's original-stem path no longer exists in either dir.
        assert not sidecar.exists()
        assert not (dst_dir / "water.molstruct.json").exists()

    def test_move_refuses_directory(self, web_client, picker_root):
        """Moving a directory through this route: it would relocate a whole
        calculation (or a topic) with none of the layout checks the delete
        route applies, from a single drag.

        `web-api.md` § 4; `job-contracts.md` § 2.5 (the tree's three levels are
        structural).
        """
        src_dir = picker_root / "spectrum"
        other = picker_root / "other"
        other.mkdir()
        r = self._move(web_client, src_dir, other)
        assert r.status_code == 400
        assert "directories" in r.get_json()["error"]

    def test_a_move_into_a_folder_not_there_is_404(self, web_client, picker_root):
        """A move into a directory that does not exist answered by creating it
        -- a typo in `dest_dir` scatters files into new folders -- or by a 500.

        `web-api.md` § 1 status table: the one must-exist answer.
        """
        src = picker_root / "config.json"
        r = self._move(web_client, src, picker_root / "does-not-exist")
        assert r.status_code == 404, r.get_json()
        assert "path does not exist" in r.get_json()["error"]
        assert src.exists()

    def test_move_refuses_overwrite(self, web_client, picker_root):
        """A move that silently replaces a file at the destination: the
        overwritten file is gone, and neither name in the request refers to it.

        `web-api.md` § 1 status table (409).
        """
        src = picker_root / "config.json"
        dst_dir = picker_root / "spectrum"
        # Pre-existing file at dst with same name.
        (dst_dir / "config.json").write_text("existing\n")
        r = self._move(web_client, src, dst_dir)
        assert r.status_code == 409
        assert (dst_dir / "config.json").read_text() == "existing\n"
        assert src.exists()

    def test_move_refuses_canonical_topic_dir(self, web_client, picker_root):
        """Moving a canonical-topic dir would orphan the project
        layout — same protection as rename + delete."""
        proj = picker_root / "proj"
        proj.mkdir()
        (proj / "spectrum").mkdir()
        other_proj = picker_root / "other"
        other_proj.mkdir()
        r = self._move(web_client, proj / "spectrum", other_proj)
        # Either the canonical-topic guard catches it (400) or the
        # directory-refusal does (400).  Both are correct rejections.
        assert r.status_code == 400

    def test_move_sidecar_failure_rolls_back_structure(
            self, web_client, picker_root, monkeypatch):
        """2026-06-12 audit follow-up: when the structure leg of a
        sidecar-paired move succeeds but the sidecar leg fails, the
        backend must roll the structure back to its original path so
        the user doesn't end up with an orphaned half-moved pair.

        Setup: real water.xyz + water.molstruct.json in a project
        dir.  Patch ``os.replace`` to throw IOError on the SECOND
        call (the sidecar leg) — first call (structure leg)
        succeeds normally: a disk that fills between the two legs is
        a state no run here makes on demand, and without it the
        rollback goes unseen.  Endpoint should return 500 with a
        "rolled back" message and the source files must still exist
        in their original location.
        """
        import os
        struct, sidecar = _seed_paired(picker_root, stem="water")
        dst_dir = picker_root / "structures"
        dst_dir.mkdir()

        real_replace = os.replace
        calls = {"n": 0}
        def _fake_replace(a, b):
            calls["n"] += 1
            # First call = structure leg.  Let it succeed.
            # Second call = sidecar leg.  Throw.
            # Third call (rollback) = structure leg back.  Let it
            # succeed via the real call.
            if calls["n"] == 2:
                raise OSError(28, "no space left on device (simulated)")
            return real_replace(a, b)
        monkeypatch.setattr(os, "replace", _fake_replace)

        r = web_client.post("/api/files/move", json={
            "path":     str(struct), "dest_dir": str(dst_dir),
        })
        assert r.status_code == 500
        body = r.get_json()
        assert "rolled back" in body["error"].lower(), (
            f"expected rollback message; got {body['error']!r}"
        )
        # Source pair still where it started.
        assert struct.exists()
        assert sidecar.exists()
        # Destination pair NOT present (rollback undid the
        # structure leg; sidecar leg never landed).
        assert not (dst_dir / "water.xyz").exists()
        assert not (dst_dir / "water.molstruct.json").exists()


# --------------------------------------------------------------------- #
#  POST /api/files/copy                                                 #
# --------------------------------------------------------------------- #


class TestFilesCopy:
    """Copy a file inside the picker roots.  Source remains in place;
    sidecar pairs with the copy.  Cross-dir + same-dir-different-name
    are both supported."""

    def _copy(self, web_client, path: Path, dest_dir: Path, new_name=None):
        body = {"path": str(path), "dest_dir": str(dest_dir)}
        if new_name is not None:
            body["new_name"] = new_name
        return web_client.post("/api/files/copy", json=body)

    def test_copy_file_to_new_dir(self, web_client, picker_root):
        """A copy that MOVES (source gone) or that lands a truncated file. The
        byte comparison is what separates a real copy from a created-and-empty
        one.

        `web-api.md` § 4 (`POST /api/files/copy`).
        """
        src = picker_root / "config.json"
        original = src.read_text()
        dst_dir = picker_root / "spectrum"
        r = self._copy(web_client, src, dst_dir)
        assert r.status_code == 200, r.get_data(as_text=True)
        assert src.exists()           # source preserved
        assert (dst_dir / "config.json").read_text() == original

    def test_copy_with_rename(self, web_client, picker_root):
        """`new_name` ignored on copy, which turns every rename-copy into a
        same-name copy and therefore a 409 the user did not ask for.

        `web-api.md` § 4 (`POST /api/files/copy`).
        """
        src = picker_root / "config.json"
        dst_dir = picker_root / "spectrum"
        r = self._copy(web_client, src, dst_dir, new_name="backup.json")
        assert r.status_code == 200
        assert (dst_dir / "backup.json").exists()
        assert src.exists()

    def test_copy_same_dir_requires_new_name(self, web_client, picker_root):
        """A copy onto itself: source and destination are one path, so an
        implementation that opens the destination for writing first truncates
        the very file it is copying.

        `web-api.md` § 4 (`POST /api/files/copy`).
        """
        src = picker_root / "spectrum" / "BDT" / "water_spectra.spectra.json"
        was = src.read_text()
        r = self._copy(web_client, src, src.parent)
        # Same path = source.  Refused.
        assert r.status_code == 400
        assert "resolve to the same path" in r.get_json()["error"]
        assert src.read_text() == was

    def test_copy_xyz_takes_sidecar(self, web_client, picker_root):
        """A copied structure arriving without its sidecar: the copy silently
        loses the regions and frozen atoms, and the difference from the
        original surfaces only in a later calculation. The verbatim payload
        comparison is what proves the sidecar was COPIED rather than rebuilt.

        `projects.md` § 4.1, `model/structure.md` § 2.4.
        """
        struct, sidecar = _seed_paired(picker_root, stem="water")
        dst_dir = picker_root / "structures"
        dst_dir.mkdir()
        r = self._copy(web_client, struct, dst_dir, new_name="backup.xyz")
        assert r.status_code == 200
        # Source pair preserved.
        assert struct.exists()
        assert sidecar.exists()
        # Destination pair present.
        assert (dst_dir / "backup.xyz").exists()
        assert (dst_dir / "backup.molstruct.json").exists()
        # Sidecar payload preserved verbatim.
        assert (
            (dst_dir / "backup.molstruct.json").read_text()
            == sidecar.read_text()
        )

    def test_copy_refuses_overwrite(self, web_client, picker_root):
        """A copy that overwrites a file at the destination -- the same silent
        loss as move, with the source still present to make it look harmless.

        `web-api.md` § 1 status table (409).
        """
        src = picker_root / "config.json"
        dst_dir = picker_root / "spectrum"
        (dst_dir / "config.json").write_text("existing\n")
        r = self._copy(web_client, src, dst_dir)
        assert r.status_code == 409
        assert (dst_dir / "config.json").read_text() == "existing\n"

    def test_copy_refuses_directory(self, web_client, picker_root):
        """A recursive directory copy from one click: on a run directory that
        duplicates gigabytes of restart files inside a request thread.

        `web-api.md` § 4 and § 1a (the three-second rule).
        """
        src_dir = picker_root / "spectrum"
        other = picker_root / "other"
        other.mkdir()
        r = self._copy(web_client, src_dir, other)
        assert r.status_code == 400

    def test_copy_sidecar_failure_unlinks_half_copy(
            self, web_client, picker_root, monkeypatch):
        """2026-06-12 audit follow-up: when the structure leg of a
        sidecar-paired copy succeeds but the sidecar leg fails, the
        backend must unlink the half-copied structure file so the
        user doesn't end up with an orphaned structure-without-its-
        sidecar at the destination.

        Setup: real water.xyz + water.molstruct.json.  Patch
        ``shutil.copy2`` to throw on the SECOND call (the sidecar
        leg) — first call (structure leg) copies normally: a disk
        that fills between the two legs is a state no run here makes
        on demand, and without it the cleanup goes unseen.
        Endpoint should return 500 mentioning the half-copy
        cleanup AND the destination structure must NOT exist
        afterwards (we ate our own dog food).
        """
        import shutil
        struct, sidecar = _seed_paired(picker_root, stem="water")
        dst_dir = picker_root / "structures"
        dst_dir.mkdir()

        real_copy2 = shutil.copy2
        calls = {"n": 0}
        def _fake_copy2(a, b):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError(28, "no space left on device (simulated)")
            return real_copy2(a, b)
        monkeypatch.setattr(shutil, "copy2", _fake_copy2)

        r = web_client.post("/api/files/copy", json={
            "path":     str(struct), "dest_dir": str(dst_dir),
        })
        assert r.status_code == 500
        body = r.get_json()
        assert "half-paired" in body["error"].lower() \
            or "removed" in body["error"].lower(), (
            f"expected cleanup message; got {body['error']!r}"
        )
        # Source pair preserved.
        assert struct.exists()
        assert sidecar.exists()
        # Destination structure unlinked + sidecar never landed.
        assert not (dst_dir / "water.xyz").exists()
        assert not (dst_dir / "water.molstruct.json").exists()


@pytest.mark.parametrize("verb", ["move", "copy"])
def test_a_file_is_never_placed_in_the_projects_root(web_client, picker_root, verb):
    """`projects.md` § 4.1: the projects root holds projects, made by New
    project alone, so no file is moved or copied into it, as none is written
    or uploaded there (`files._below_root`).  THE SILENT FAILURE: a file
    beside the projects in the sidebar's top list, in no project."""
    src = picker_root / "spectrum" / "BDT" / "water_spectra.spectra.json"
    r = web_client.post(f"/api/files/{verb}",
                        json={"path": str(src), "dest_dir": str(picker_root)})
    assert r.status_code == 400, r.get_json()
    assert "cannot place a file directly in the projects root" in (
        r.get_json()["error"])
    assert src.exists() and not (picker_root / src.name).exists()


@pytest.mark.parametrize("verb", ["rename", "move", "copy"])
def test_a_structure_keeps_its_xyz(web_client, picker_root, verb):
    """`model/structure.md` § 2.4 (the user, 2026-11-10): a structure's `.xyz`
    taken to another name is refused, 400, naming the `.xyz` to give it, and
    nothing moves (`StructureCodec.refused_name`).  THE SILENT FAILURE: XYZ
    text under a `.pdb` name, which then fails to load as a PDB, its sidecar
    carried to a name nothing pairs."""
    struct, sidecar = _seed_paired(picker_root, "spectrum", stem="water")
    body = ({"path": str(struct), "new_name": "protein.pdb"}
            if verb == "rename" else
            {"path": str(struct), "dest_dir": str(picker_root / "spectrum" / "BDT"),
             "new_name": "protein.pdb"})
    r = web_client.post(f"/api/files/{verb}", json=body)
    assert r.status_code == 400, r.get_json()
    assert "Name it protein.xyz" in r.get_json()["error"]
    assert struct.exists() and sidecar.exists()
    assert not list(picker_root.rglob("protein*"))


@pytest.mark.parametrize("verb", ["move", "copy"])
def test_a_link_at_the_destination_is_an_entry_there(web_client, picker_root,
                                                     tmp_path, verb):
    """`projects.md` § 4.1: a destination name anything holds is refused,
    409 -- a link too, a dangling one included (`files._pair_to`).  THE
    SILENT FAILURE: a copy that follows the link and writes wherever it
    points, out of the tree; a move that replaces the link unseen."""
    src = picker_root / "config.json"
    dst_dir = picker_root / "spectrum"
    outside = tmp_path / "outside.json"
    (dst_dir / "config.json").symlink_to(outside)
    r = web_client.post(f"/api/files/{verb}",
                        json={"path": str(src), "dest_dir": str(dst_dir)})
    assert r.status_code == 409, r.get_json()
    assert "destination already exists" in r.get_json()["error"]
    assert not outside.exists()
    assert (dst_dir / "config.json").is_symlink() and src.exists()


# --------------------------------------------------------------------- #
#  DELETE /api/files/delete                                             #
# --------------------------------------------------------------------- #


#: A LINK IS THE ENTRY A PERSON PICKED (`web/projects.md` § 4.1): each
#: mutation acts on the link, never on what it points to -- (route, method,
#: what the link points to, the request body, where the link is after).
#: The silent failure (F12's review, I-D1): deleting a link to a
#: calculation's folder removed the folder whole, a rename renamed it, a copy
#: copied its file; then a link out of the tree, or to another project's
#: topic folder, placed by where it pointed (F12 fix 3's review).
_LINK_ROWS = [
    pytest.param("/api/files/delete", "delete", "folder",
                 lambda link, root: {"path": str(link), "recursive": True},
                 lambda link, root: None, id="delete-a-link-to-a-folder"),
    pytest.param("/api/files/delete", "delete", "outside",
                 lambda link, root: {"path": str(link)},
                 lambda link, root: None, id="delete-a-link-out-of-the-tree"),
    pytest.param("/api/files/rename", "post", "folder",
                 lambda link, root: {"path": str(link), "new_name": "pseudos"},
                 lambda link, root: link.parent / "pseudos",
                 id="rename-a-link-to-a-folder"),
    pytest.param("/api/files/rename", "post", "topic",
                 lambda link, root: {"path": str(link), "new_name": "theirs"},
                 lambda link, root: link.parent / "theirs",
                 id="rename-a-link-to-another-projects-topic"),

    pytest.param("/api/files/move", "post", "folder",
                 lambda link, root: {"path": str(link),
                                     "dest_dir": str(root / "proj" / "spectrum")},
                 lambda link, root: root / "proj" / "spectrum" / "the-link",
                 id="move-a-link-to-a-folder"),
]


@pytest.mark.parametrize("route, method, points_at, body, after", _LINK_ROWS)
def test_a_link_is_acted_on_never_what_it_points_to(
        web_client, picker_root, tmp_path, route, method, points_at, body, after):
    """A link a person made inside a project is deleted, renamed, copied or
    moved as the link: what it points to stays where it is, whole."""
    import os
    for name in ("proj", "other"):
        r = web_client.post("/api/projects/create", json={"name": name})
        assert r.status_code == 200, r.get_json()
    calc = picker_root / "proj" / "optimization" / "calcA"
    calc.mkdir(parents=True)
    (calc / "notes.txt").write_text("the calculation's own file\n")
    outside = tmp_path / "outside-the-tree"
    outside.mkdir()
    target = {"folder": calc, "file": calc / "notes.txt", "outside": outside,
              "topic": picker_root / "other" / "structure"}[points_at]
    link = picker_root / "proj" / "user" / "the-link"
    os.symlink(target, link)
    before = sorted(x.name for x in target.iterdir()) if target.is_dir() else (
        target.read_text())
    r = getattr(web_client, method)(route, json=body(link, picker_root))
    assert r.status_code == 200, r.get_data(as_text=True)
    assert (sorted(x.name for x in target.iterdir()) if target.is_dir()
            else target.read_text()) == before
    now = after(link, picker_root)
    if now is None:
        assert not os.path.lexists(link)
    else:
        assert now.is_symlink() and os.readlink(now) == str(target), now


def test_a_copy_of_a_link_is_a_file_of_its_own(web_client, picker_root):
    """A copy copies what a link inside the tree points to, as `cp` does,
    under the link's name -- a file of its own, so editing the copy leaves
    the original as it was.  The silent failure (F12 fix 3's review): the
    copy was a second link, and editing it edited the original."""
    import os
    r = web_client.post("/api/projects/create", json={"name": "proj"})
    assert r.status_code == 200, r.get_json()
    original = picker_root / "proj" / "notes.txt"
    original.write_text("the original\n")
    link = picker_root / "proj" / "user" / "notes-link.txt"
    os.symlink(original, link)
    r = web_client.post("/api/files/copy", json={"path": str(link),
                                                 "dest_dir": str(link.parent),
                                                 "new_name": "copied.txt"})
    assert r.status_code == 200, r.get_json()
    copied = link.parent / "copied.txt"
    assert not copied.is_symlink() and copied.read_text() == "the original\n"
    copied.write_text("edited\n")
    assert original.read_text() == "the original\n"


class TestFilesDelete:
    """Validation contract per the endpoint docstring:
      * inside an allowed root + depth >= 1
      * not a canonical-topic dir at depth 2
      * recursive=true required for non-empty directories
    Matches the JS-side ``_isDeletableEntry`` gate so the user
    never sees a UI control that the backend would refuse."""

    def _delete(self, web_client, path, recursive=False):
        return web_client.delete(
            "/api/files/delete",
            json={"path": str(path), "recursive": recursive},
        )

    # --- happy paths ---------------------------------------------- #

    def test_delete_file_happy_path(self, web_client, picker_root):
        """Delete reporting success without removing the file -- the sidebar
        row disappears and comes back on refresh -- or taking the parent
        directory with it.

        `web-api.md` § 4 (`DELETE /api/files/delete`).
        """
        target = picker_root / "proj" / "spectrum" / "geom.xyz"
        target.parent.mkdir(parents=True)
        target.write_text("2\nh2\nH 0 0 0\nH 0.74 0 0\n")
        assert target.exists()
        r = self._delete(web_client, target)
        assert r.status_code == 200, r.get_data(as_text=True)
        body = r.get_json()
        assert body["ok"] is True
        assert body["path"] == str(target)
        assert not target.exists()
        # Parent directory untouched.
        assert target.parent.is_dir()

    def test_delete_empty_dir_happy_path(self, web_client, picker_root):
        """An empty directory refused as 'not a file' would leave the user no
        way to remove a folder they made by mistake; the recursive flag exists
        for NON-empty ones.

        `web-api.md` § 4 (`DELETE /api/files/delete`).
        """
        target = picker_root / "proj" / "user" / "scratch"
        target.mkdir(parents=True)
        r = self._delete(web_client, target)
        assert r.status_code == 200
        assert not target.exists()

    def test_delete_recursive_removes_non_empty_dir(self, web_client, picker_root):
        """`recursive=true` honoured only one level deep, leaving a half-
        emptied tree the sidebar still shows.

        `web-api.md` § 4 (`DELETE /api/files/delete`).
        """
        # Free-form subdir inside user/ so the canonical-topic
        # protection doesn't apply.
        target = picker_root / "proj" / "user" / "scratch"
        target.mkdir(parents=True)
        (target / "a.txt").write_text("x")
        (target / "nested").mkdir()
        (target / "nested" / "b.txt").write_text("y")
        r = self._delete(web_client, target, recursive=True)
        assert r.status_code == 200
        assert not target.exists()

    # --- rejection paths ----------------------------------------- #

    def test_delete_missing_body_400(self, web_client):
        """A DELETE with no JSON at all reaching `body['path']`: a 500 on a
        request that is merely malformed, and -- if the code defaulted instead
        -- a delete of whatever that default resolves to.

        `web-api.md` § 1 status table; the branch is the route's
        `request.get_json(silent=True) or {}`.
        """
        # No JSON body at all.
        r = web_client.delete("/api/files/delete")
        assert r.status_code == 400
        assert "path" in r.get_json()["error"]

    def test_delete_missing_path_400(self, web_client):
        """A body carrying `recursive` but no `path` -- the dangerous shape,
        because everything else a delete needs is present.

        `web-api.md` § 1 status table; the route's `not raw_path.strip()`
        branch, which also covers a whitespace-only path.
        """
        r = web_client.delete("/api/files/delete", json={"recursive": True})
        assert r.status_code == 400
        assert "path" in r.get_json()["error"]

    def test_delete_nonexistent_path_404(self, web_client, picker_root):
        """A delete of something already gone answered 200, so the UI reports a
        removal that never happened and a client retrying a failed delete
        cannot tell success from absence.

        `web-api.md` § 1 status table.
        """
        target = picker_root / "proj" / "ghost.xyz"
        # ``ghost.xyz``'s parent ``proj`` doesn't exist either; the
        # resolver still computes a path inside the root, and the
        # existence check returns 404.
        (picker_root / "proj").mkdir(parents=True)
        r = self._delete(web_client, target)
        assert r.status_code == 404

    def test_delete_dot_dot_in_path_rejected(self, web_client, picker_root):
        """A raw `..` in a delete path.

        `web-api.md` § 2.1. The distinct case
        (a `..` that cancels back inside the root) is pinned on `write`, not
        here.
        """
        # Defense in depth: ``..`` in the raw string is rejected.
        r = web_client.delete(
            "/api/files/delete",
            json={"path": str(picker_root) + "/proj/../../etc"},
        )
        assert r.status_code == 400
        assert ".." in r.get_json()["error"]

    def test_delete_picker_root_itself_rejected(self, web_client, picker_root):
        """`recursive=true` on `projects/` itself -- one request removes every
        project on the machine.

        `job-contracts.md` § 2.5 (depth 0 is the tree). The depth rule is the
        route's own decision, not the fence's, which is why it needs its own
        test.
        """
        # Cannot delete projects/ -- depth-0 protection.
        r = self._delete(web_client, picker_root, recursive=True)
        assert r.status_code == 400
        err = r.get_json()["error"]
        assert "root" in err.lower()

    def test_delete_canonical_topic_dir_rejected(self, web_client, picker_root):
        """Removing `projects/<proj>/spectrum/` orphans the layout: every later
        tab that resolves a run by topic finds nothing. The refusal must hold
        even with `recursive=true`, which is exactly when the user believes
        they authorised it.

        `job-contracts.md` § 2.5. The final assertion -- the directory still
        exists -- is what separates a refusal from a report.
        """
        # projects/<proj>/spectrum/ is a canonical topic at depth 2.
        # Refused even with recursive=true -- protect the layout.
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        (target / "run.molwatch.log").write_text("dummy\n")
        r = self._delete(web_client, target, recursive=True)
        assert r.status_code == 400
        err = r.get_json()["error"]
        assert "spectrum" in err
        assert target.exists(), "target must not have been deleted"

    def test_delete_user_topic_dir_rejected(self, web_client, picker_root):
        """`user` being treated as an ordinary folder because it is the free-
        form one. It is a canonical topic, and losing it takes the whole
        workspace with it.

        `job-contracts.md` § 2.5 (`user` is a topic).
        """
        target = picker_root / "proj" / "user"
        target.mkdir(parents=True)
        r = self._delete(web_client, target)
        assert r.status_code == 400
        err = r.get_json()["error"]
        assert "user" in err
        assert target.exists()

    def test_delete_subdir_under_canonical_topic_allowed(self, web_client,
                                                          picker_root):
        """The topic guard applied to everything BELOW the topic: a user could
        then never delete a run directory (`spectrum/water_v1/`), which is the
        normal workflow.

        `job-contracts.md` § 2.5 -- the protection is at depth 2 only.
        """
        # depth-3 free-form subdir IS deletable, even when its parent
        # is a canonical topic.  This is the canonical user workflow:
        # ``projects/<proj>/spectrum/<run>/`` can be removed.
        target = picker_root / "proj" / "spectrum" / "water_v1"
        target.mkdir(parents=True)
        r = self._delete(web_client, target)
        assert r.status_code == 200
        assert not target.exists()

    def test_delete_file_named_canonical_topic_allowed(self, web_client,
                                                        picker_root):
        """The topic guard matching on NAME alone: a plain file called
        `spectrum` at depth 2 would become undeletable, with a message about
        the project layout that does not apply to it.

        `job-contracts.md` § 2.5 -- the guard is about directories, because
        only a directory can hold the layout.
        """
        # The canonical-topic guard fires only for DIRECTORIES.  A
        # plain file at depth 2 named ``spectrum`` (no extension) is
        # deletable -- it's not the layout-orphaning case.
        target = picker_root / "proj" / "spectrum"
        target.parent.mkdir(parents=True)
        target.write_text("not a directory\n")  # plain file
        r = self._delete(web_client, target)
        assert r.status_code == 200, r.get_data(as_text=True)
        assert not target.exists()

    def test_delete_non_empty_dir_without_recursive_409(self, web_client,
                                                         picker_root):
        """A non-empty directory removed without the caller asking for
        recursion: the user meant to delete a folder they believed empty and
        takes its contents with it.

        `web-api.md` § 1 status table (409). Both the directory and its content
        must survive the refusal.
        """
        target = picker_root / "proj" / "user" / "scratch"
        target.mkdir(parents=True)
        (target / "f.txt").write_text("x")
        r = self._delete(web_client, target, recursive=False)
        assert r.status_code == 409
        err = r.get_json()["error"]
        assert "recursive" in err
        assert target.exists()
        assert (target / "f.txt").exists()

    def test_delete_project_dir_with_recursive_allowed(self, web_client,
                                                        picker_root):
        """The depth-2 topic guard leaking up to depth 1: a project could never
        be removed through the UI even when the user explicitly asked to.

        `job-contracts.md` § 2.5 -- depth 1 is a project, and deleting one
        deliberately is legitimate.
        """
        # depth-1 = a project dir.  Deletable with recursive=true
        # because the user explicitly wants to nuke the project.
        # The canonical-topic guard only fires at depth 2.
        target = picker_root / "doomed_project"
        target.mkdir()
        (target / "spectrum").mkdir()
        (target / "spectrum" / "f.txt").write_text("x")
        r = self._delete(web_client, target, recursive=True)
        assert r.status_code == 200
        assert not target.exists()


# --------------------------------------------------------------------- #
#  /api/files/upload                                                    #
# --------------------------------------------------------------------- #


class TestFilesUpload:
    """Multipart upload into a sidebar-visible directory.  Same depth
    rules as /api/files/write (no uploads directly into the picker
    root; target_dir must exist as a directory) plus a filename
    regex distinct from validate_name (dots allowed for extensions)."""

    def _post(self, web_client, target_dir, filename, content=b"hello\n", **form):
        import io
        return web_client.post(
            "/api/files/upload",
            data={
                "target_dir": str(target_dir),
                "file": (io.BytesIO(content), filename),
                **form,
            },
            content_type="multipart/form-data",
        )

    @staticmethod
    def _water(dz):
        """A water molecule's .xyz, as the codec's own text writes it."""
        import numpy as np
        from molbuilder.structure import Structure
        return Structure(elements=["O", "H", "H"], positions=np.array(
            [[0, 0, dz], [0.757, 0.586, dz], [-0.757, 0.586, dz]])
            ).to_xyz().encode()

    def test_an_uploaded_structure_is_written_as_a_pair(self, web_client,
                                                        picker_root):
        """`model/structure.md` § 2.4: a structure file reaches disk only
        through the codec.  Uploaded, it is read as an import is read and
        written as a pair; sent again, the one 409 names both halves; a yes
        replaces both at once, so the pair reads the new atoms.

        THE SILENT FAILURE (through 2.69.9): the upload wrote the bytes as
        they came, and a replaced `.xyz` kept the sidecar of other atoms,
        which the next load refused as changed since it was written."""
        import numpy as np
        from molbuilder.workingcopy_structure import StructureCodec
        target = picker_root / "proj" / "optimization"
        target.mkdir(parents=True)
        r = self._post(web_client, target, "water.xyz", self._water(0.0))
        assert r.status_code == 200, r.get_json()
        assert sorted(p.name for p in target.iterdir()) == [
            "water.molstruct.json", "water.xyz"]
        r = self._post(web_client, target, "water.xyz", self._water(1.0))
        assert (r.status_code, r.get_json()["replaces"]) == (
            409, ["water.xyz", "water.molstruct.json"]), r.get_json()
        r = self._post(web_client, target, "water.xyz", self._water(1.0),
                       overwrite="true")
        assert r.status_code == 200, r.get_json()
        read = StructureCodec().load(target / "water.xyz")
        assert np.allclose(read.positions[:, 2], 1.0), read.positions

    def test_an_uploaded_pdb_is_imported_as_its_xyz_pair(self, web_client,
                                                         picker_root,
                                                         data_dir):
        """`model/structure.md` § 2.4 (the user, 2026-11-09): a `.pdb` is read,
        never written -- uploaded, it is imported as `<stem>.xyz` with its
        sidecar, its residue identity riding the sidecar.  THE SILENT FAILURE
        (2.69.10 to 2.69.16): the upload wrote `<stem>.pdb` and a sidecar of
        its own, which a later save of `<stem>.xyz` took over."""
        from molbuilder.structure import Structure
        from molbuilder.workingcopy_structure import StructureCodec
        target = picker_root / "proj" / "structure"
        target.mkdir(parents=True)
        r = self._post(web_client, target, "prot.pdb",
                       (data_dir / _A_PDB).read_bytes())
        assert r.status_code == 200, r.get_json()
        assert r.get_json()["path"] == str(target / "prot.xyz")
        assert sorted(p.name for p in target.iterdir()) == [
            "prot.molstruct.json", "prot.xyz"]
        assert (StructureCodec().load(target / "prot.xyz").residue_names
                == Structure.from_pdb(
                    (data_dir / _A_PDB).read_text()).residue_names)

    @pytest.mark.parametrize("route", ["upload a sidecar alone",
                                       "write a structure file"])
    def test_the_byte_layer_writes_no_structure_file(self, web_client, picker_root,
                                                     route):
        """`model/structure.md` § 2.4: the content-blind layer refuses a
        sidecar uploaded alone and a structure file written as text, and the
        pair on disk is as it was; a read of it says it is not edited here."""
        target = picker_root / "proj" / "optimization"
        target.mkdir(parents=True)
        assert self._post(web_client, target, "water.xyz",
                          self._water(0.0)).status_code == 200
        before = {p.name: p.read_bytes() for p in target.iterdir()}
        if route == "upload a sidecar alone":
            r = self._post(web_client, target, "water.molstruct.json", b"{}",
                           overwrite="true")
        else:
            r = web_client.post("/api/files/write", json={
                "path": str(target / "water.xyz"), "text": "1\n\nH 0 0 0\n"})
        assert r.status_code == 400, r.get_json()
        assert {p.name: p.read_bytes() for p in target.iterdir()} == before
        read = web_client.get("/api/files/read", query_string={
            "path": str(target / "water.xyz")}).get_json()
        assert read["read_only"], read

    def test_upload_happy_path_writes_file(self, web_client, picker_root):
        """An upload that lands truncated, or under a different name than it
        reports. The byte comparison and the echoed path are what the caller
        uses to confirm the save.

        `web-api.md` § 4 (`POST /api/files/upload`), `projects.md` § 4.
        """
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        r = self._post(web_client, target, "water.spectra.json", b'{"ok":1}\n')
        assert r.status_code == 200, r.get_data(as_text=True)
        body = r.get_json()
        assert body["ok"] is True
        assert body["path"] == str(target / "water.spectra.json")
        # File landed with the content we sent.
        assert (target / "water.spectra.json").read_bytes() == b'{"ok":1}\n'
        assert body["size"] == 9
        assert body["mtime"] > 0

    def test_upload_missing_target_dir_400(self, web_client):
        """No `target_dir` answered by writing somewhere -- the CWD, or the
        first root -- instead of a named refusal.

        `web-api.md` § 1 status table.
        """
        # Missing target_dir form field.
        import io
        r = web_client.post(
            "/api/files/upload",
            data={"file": (io.BytesIO(b"x"), "x.txt")},
            content_type="multipart/form-data",
        )
        assert r.status_code == 400
        assert "target_dir" in r.get_json()["error"]

    def test_upload_missing_file_part_400(self, web_client, picker_root):
        """A multipart body with no `file` part reaching
        `request.files['file']`: a 500 (KeyError) on a request that is merely
        incomplete, which is what a mis-wired form sends.

        `web-api.md` § 1 status table.
        """
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        r = web_client.post(
            "/api/files/upload",
            data={"target_dir": str(target)},
            content_type="multipart/form-data",
        )
        assert r.status_code == 400
        assert "'file'" in r.get_json()["error"]

    def test_upload_at_root_depth_rejected(self, web_client, picker_root):
        """Uploads landing directly in `projects/`, beside the project
        directories, where nothing later can tell them apart from one.

        `job-contracts.md` § 2.5; the same depth rule `write` obeys.
        """
        # Uploading directly into the projects root (depth 0) is forbidden;
        # parallels the same rule on /api/files/write.
        r = self._post(web_client, picker_root, "stray.txt")
        assert r.status_code == 400
        assert "cannot place a file directly in the projects root" in (
            r.get_json()["error"])

    def test_an_upload_into_a_folder_not_there_is_404(self, web_client, picker_root):
        """An upload into a directory that is not there answered by creating
        the path, so a stale `target_dir` silently makes a folder instead of
        reporting that the folder is gone.

        `web-api.md` § 1 status table: the one must-exist answer.
        """
        # target_dir resolves inside the root but doesn't exist on disk.
        nonexistent = picker_root / "proj" / "ghost"
        r = self._post(web_client, nonexistent, "file.txt")
        assert r.status_code == 404, r.get_json()
        assert "path does not exist" in r.get_json()["error"]
        assert not nonexistent.exists()

    def test_upload_to_a_file_400(self, web_client, picker_root):
        """`target_dir` pointing at a file: without the directory check the
        upload either 500s on the OS error or, worse, writes THROUGH the name
        and destroys the file that was there.

        `web-api.md` § 1 status table.
        """
        # target_dir is a file, not a directory.
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        (target / "blob.bin").write_bytes(b"x")
        r = self._post(web_client, target / "blob.bin", "file.txt")
        assert r.status_code == 400
        assert "directory" in r.get_json()["error"]

    def test_upload_dot_dot_in_target_rejected(self, web_client, picker_root):
        """A raw `..` in `target_dir` reaching resolution.

        `web-api.md` § 2.1. This target resolves outside the root, so
        containment refuses it without the string check -- the `..` test is
        defence in depth over the resolution step.
        """
        # Defense in depth: '..' in raw target_dir string is rejected
        # even though the resolution step would also catch it.
        r = self._post(web_client, str(picker_root) + "/proj/../..", "file.txt")
        assert r.status_code == 400
        assert ".." in r.get_json()["error"]

    def test_upload_existing_filename_409(self, web_client, picker_root):
        """An upload silently replacing a file of the same name: the user drops
        a second `notes.txt` into a run folder and the first is gone with no
        prompt.

        `web-api.md` § 1 status table (409). Refusal is the default;
        `overwrite` is the opt-in -- and the answer is the one every write
        door gives, which the files door asks about (`projects.md` § 3:
        `needsOverwrite`, `replaces`).
        """
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        (target / "notes.txt").write_text("existing\n")
        r = self._post(web_client, target, "notes.txt", b"replacement\n")
        assert r.status_code == 409
        assert (r.get_json()["needsOverwrite"],
                r.get_json()["replaces"]) == (True, ["notes.txt"]), r.get_json()
        # Original file content is untouched.
        assert (target / "notes.txt").read_text() == "existing\n"

    def test_upload_overwrite_replaces_existing(self, web_client, picker_root):
        """Phase 6e: ``overwrite=true`` lets the upload endpoint
        replace an existing file.  Used by the embed's
        save-to-project for animation / image (Blob) exports, whose
        binary writes route through upload."""
        import io
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        (target / "movie.gif").write_bytes(b"old-bytes")
        r = web_client.post(
            "/api/files/upload",
            data={
                "target_dir": str(target),
                "file":       (io.BytesIO(b"new-bytes"), "movie.gif"),
                "overwrite":  "true",
            },
            content_type="multipart/form-data",
        )
        assert r.status_code == 200, r.get_data(as_text=True)
        body = r.get_json()
        assert body["ok"] is True
        assert (target / "movie.gif").read_bytes() == b"new-bytes"

    def test_upload_overwrite_false_still_409(self, web_client, picker_root):
        """Without overwrite (or with overwrite=false), conflict is
        still 409 — same as the no-flag default."""
        import io
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        (target / "movie.gif").write_bytes(b"original")
        r = web_client.post(
            "/api/files/upload",
            data={
                "target_dir": str(target),
                "file":       (io.BytesIO(b"replacement"), "movie.gif"),
                "overwrite":  "false",
            },
            content_type="multipart/form-data",
        )
        assert r.status_code == 409
        assert (target / "movie.gif").read_bytes() == b"original"

    def test_upload_auto_rename_picks_unused_name(
            self, web_client, picker_root):
        """Phase 6e: ``auto_rename=true`` resolves a collision by
        appending ``-2``, ``-3``, ... until a free slot is found.
        Used by the embed's export-params dialog so a re-save of
        the default filename produces a new file rather than
        clobbering."""
        import io
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        (target / "movie.gif").write_bytes(b"first")
        r = web_client.post(
            "/api/files/upload",
            data={
                "target_dir":  str(target),
                "file":        (io.BytesIO(b"second"), "movie.gif"),
                "auto_rename": "true",
            },
            content_type="multipart/form-data",
        )
        assert r.status_code == 200, r.get_data(as_text=True)
        body = r.get_json()
        assert body["ok"] is True
        # Server picked "movie-2.gif"; original is untouched.
        assert body["path"] == str(target / "movie-2.gif")
        assert (target / "movie.gif").read_bytes() == b"first"
        assert (target / "movie-2.gif").read_bytes() == b"second"

    def test_upload_auto_rename_walks_past_multiple_collisions(
            self, web_client, picker_root):
        """When -2, -3 are also taken, the picker continues to -4."""
        import io
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        for name in ["movie.gif", "movie-2.gif", "movie-3.gif"]:
            (target / name).write_bytes(b"prior")
        r = web_client.post(
            "/api/files/upload",
            data={
                "target_dir":  str(target),
                "file":        (io.BytesIO(b"new"), "movie.gif"),
                "auto_rename": "true",
            },
            content_type="multipart/form-data",
        )
        assert r.status_code == 200, r.get_data(as_text=True)
        body = r.get_json()
        assert body["path"] == str(target / "movie-4.gif")
        assert (target / "movie-4.gif").read_bytes() == b"new"

    def test_auto_rename_passes_a_name_a_link_holds(
            self, web_client, picker_root, tmp_path):
        """`projects.md` § 4.1: an upload's auto-renamed name is one nothing
        holds -- a link, a dangling one included, holds its name
        (`files._next_free_name`).  THE SILENT FAILURE: the upload refused
        at a name the server picked itself, or written through the link out
        of the tree."""
        import io
        import os
        target = picker_root / "proj"
        target.mkdir(parents=True)
        (target / "notes.txt").write_text("first\n")
        outside = tmp_path / "outside.txt"
        os.symlink(str(outside), str(target / "notes-2.txt"))
        r = web_client.post("/api/files/upload", data={
            "target_dir": str(target),
            "file": (io.BytesIO(b"second\n"), "notes.txt"),
            "auto_rename": "true"}, content_type="multipart/form-data")
        assert r.status_code == 200, r.get_json()
        assert r.get_json()["path"] == str(target / "notes-3.txt")
        assert (target / "notes-3.txt").read_text() == "second\n"
        assert not outside.exists()
        assert (target / "notes-2.txt").is_symlink()

    def test_upload_auto_rename_no_collision_uses_original_name(
            self, web_client, picker_root):
        """auto_rename is a no-op when the original name is free —
        the file lands at the requested path."""
        import io
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        r = web_client.post(
            "/api/files/upload",
            data={
                "target_dir":  str(target),
                "file":        (io.BytesIO(b"x"), "fresh.gif"),
                "auto_rename": "true",
            },
            content_type="multipart/form-data",
        )
        assert r.status_code == 200
        assert r.get_json()["path"] == str(target / "fresh.gif")

    def test_upload_refuses_to_write_through_symlink(
            self, web_client, picker_root, tmp_path):
        """Phase 6e second-review LANDMINE #18: a symlink at the
        destination must NOT be followed.  Otherwise an attacker
        could plant a dangling symlink pointing at a sensitive
        file and a subsequent upload would clobber it through the
        link."""
        import io, os
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        # Plant a dangling symlink at the upload target.  Use an
        # outside-roots target so we can verify nothing was
        # written there even when the upload succeeds elsewhere.
        outside = tmp_path / "outside-target"
        os.symlink(str(outside), str(target / "movie.gif"))
        r = web_client.post(
            "/api/files/upload",
            data={
                "target_dir":  str(target),
                "file":        (io.BytesIO(b"replaced"), "movie.gif"),
                "overwrite":   "true",
            },
            content_type="multipart/form-data",
        )
        assert r.status_code == 400, r.get_data(as_text=True)
        assert "symlink" in r.get_json()["error"]
        # The link target was never created; the link itself is
        # still where we planted it.
        assert not outside.exists()
        assert (target / "movie.gif").is_symlink()


    def test_upload_filename_with_path_separator_400(self, web_client, picker_root):
        """A filename carrying a SPACE being accepted -- despite this test's
        name, which claims the path-separator case. The body sends 'has
        space.txt'; separators are stripped by `os.path.basename` before
        validation and are covered by `test_upload_strips_client_path_prefix`.

        `web-api.md` § 4 (`POST /api/files/upload`, the filename regex).
        """
        # ``file.filename`` may carry the client's full path on some
        # browsers; we basename it server-side.  (Browsers normally send
        # just the basename.)
        import io
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        # werkzeug normalises some path prefixes; we test the regex
        # by sending a value that survives basename().
        r = web_client.post(
            "/api/files/upload",
            data={
                "target_dir": str(target),
                "file": (io.BytesIO(b"x"), "has space.txt"),
            },
            content_type="multipart/form-data",
        )
        assert r.status_code == 400
        assert "unsupported" in r.get_json()["error"]

    def test_upload_dotfile_rejected(self, web_client, picker_root):
        """A dotfile uploaded into a folder whose listing filters dotfiles out:
        the file exists, occupies the name, and the user cannot see it to
        delete it.

        `projects.md` § 4 (hidden entries are never listed); the filename
        anchor is `^[A-Za-z0-9]`.
        """
        # Leading-dot filenames (.bashrc etc.) are rejected by the
        # ^[A-Za-z0-9] anchor.  Matches the sidebar list endpoint's
        # hidden-filter so we don't upload files that wouldn't show
        # up in the sidebar.
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        r = self._post(web_client, target, ".bashrc")
        assert r.status_code == 400
        assert "unsupported" in r.get_json()["error"]

    def test_upload_strips_client_path_prefix(self, web_client, picker_root):
        """A browser sending the full client path as the filename (`/tmp/from-
        client/notes.txt`) either being refused as invalid -- an upload that
        works in one browser and not another -- or reaching the writer with
        separators still in it.

        `web-api.md` § 4 (`POST /api/files/upload`). This is the real path-
        separator case; `test_upload_filename_with_path_separator_400` does not
        cover it despite its name.
        """
        # Some browsers / curl invocations send the FULL client path
        # as ``file.filename``.  ``os.path.basename`` strips that
        # before validation + write, so the file lands at
        # target_dir/<basename>.
        import io
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        r = web_client.post(
            "/api/files/upload",
            data={
                "target_dir": str(target),
                "file": (io.BytesIO(b"data\n"), "/tmp/from-client/notes.txt"),
            },
            content_type="multipart/form-data",
        )
        assert r.status_code == 200, r.get_data(as_text=True)
        body = r.get_json()
        assert body["path"] == str(target / "notes.txt")
        assert (target / "notes.txt").read_bytes() == b"data\n"


class TestFilesWriteRefusals:
    """The text write refuses a path the upload refuses -- a link out of the
    tree, a name the upload does not take -- on plain text files: a
    structure file is the structure door's (`model/structure.md` § 2.4)."""

    def _post(self, web_client, path, text, **extra):
        body = {"path": str(path), "text": text}
        body.update(extra)
        return web_client.post(
            "/api/files/write",
            json=body,
        )

    def test_a_write_at_a_link_out_of_the_tree_is_refused(
            self, web_client, picker_root, tmp_path):
        """LANDMINE #18 mirror for the text-write path: a link at the path,
        pointing out of the tree, is never followed -- the fence resolves
        the path, the link included, and refuses where it leads
        (`files._resolve_within_roots`, `web-api.md` § 2.1)."""
        import os
        target = picker_root / "proj"
        target.mkdir(parents=True)
        outside = tmp_path / "outside.txt"
        os.symlink(str(outside), str(target / "linky.txt"))
        r = self._post(web_client, target / "linky.txt", "data\n")
        assert r.status_code == 400
        assert "is outside every configured root" in r.get_json()["error"]
        assert not outside.exists()

    def test_write_refuses_directory_target(
            self, web_client, picker_root):
        """Phase 6e third-review POLISH-3: writing to a directory
        path should 400 with a clean message rather than 500'ing
        on IsADirectoryError."""
        target = picker_root / "proj" / "spectrum"
        target.mkdir(parents=True)
        # Try to write to the directory itself.
        r = self._post(web_client, target, "data\n")
        assert r.status_code == 400, r.get_data(as_text=True)
        assert "path is a directory, not a file" in r.get_json()["error"]

    def test_write_rejects_leading_space_filename(
            self, web_client, picker_root):
        """Phase 6e sixth-review LANDMINE-6: ``/api/files/write``
        must reject the same filenames ``/upload`` does.  Leading
        space is the canonical case the sixth audit flagged."""
        target = picker_root / "proj"
        target.mkdir(parents=True)
        r = self._post(web_client, target / " foo.txt", "data\n")
        assert r.status_code == 400
        assert "unsupported" in r.get_json()["error"].lower()
        # Confirm the file was NOT written.
        assert not (target / " foo.txt").exists()

    def test_write_rejects_dotfile_leaf(
            self, web_client, picker_root):
        """LANDMINE-6 mirror: dotfiles (``.bashrc``) rejected by
        /upload; same shape on /write."""
        target = picker_root / "proj"
        target.mkdir(parents=True)
        r = self._post(web_client, target / ".bashrc", "data\n")
        assert r.status_code == 400
        assert "unsupported" in r.get_json()["error"].lower()

    def test_write_upload_filename_parity(
            self, web_client, picker_root):
        """Symmetric assertion: every filename one endpoint accepts
        the other accepts; every filename one rejects the other
        rejects.  Pins the parity invariant."""
        import io
        target = picker_root / "proj"
        target.mkdir(parents=True)
        cases = [
            "good.xyz",       # accepted
            " bad.xyz",       # rejected (leading space)
            ".dotfile",       # rejected (leading dot)
            "with space.xyz", # rejected (space in middle)
            "1-numeric.xyz",  # accepted
        ]
        for name in cases:
            r_w = self._post(web_client, target / name, "x\n")
            r_u = web_client.post(
                "/api/files/upload",
                data={
                    "target_dir": str(target),
                    "file":       (io.BytesIO(b"x"), name),
                    "overwrite":  "true",
                },
                content_type="multipart/form-data",
            )
            assert r_w.status_code == r_u.status_code, (
                f"parity drift on {name!r}: write={r_w.status_code} "
                f"upload={r_u.status_code}"
            )

class TestDownloadZip:
    """The *carry a calculation without ssh* door (user, 2026-08-28), in
    two halves: ``POST /api/files/zip_prepare`` reads names and sizes and
    answers what the archive would be -- so the page asks first, with its
    size (user, 2026-10-20) -- and ``GET /api/files/download_zip?token=``
    streams it as it reads the files, its length exact
    (`docs/web/projects.md` § 4).
    """

    @staticmethod
    def _prepare(web_client, path):
        return web_client.post("/api/files/zip_prepare", json={"path": str(path)})

    def _fetch(self, web_client, path):
        """prepare -> stream, the pair the button walks."""
        pre = self._prepare(web_client, path)
        assert pre.status_code == 200, pre.get_json()
        body = pre.get_json()
        assert body["ok"] is True
        r = web_client.get("/api/files/download_zip",
                           query_string={"token": body["token"]})
        return body, r

    def test_a_directory_streams_as_its_named_zip(self, web_client, picker_root):
        """An archive whose members sit at the top level rather than under the
        folder's name -- unzipping on the far machine scatters a run's files
        into the current directory -- and bytes that do not survive the round
        trip, which is a corrupt result at the other end.

        `web-api.md` § 4 (`zip_prepare` / `download_zip`) and `projects.md` § 4
        (user, 2026-08-28: carry a calculation to another machine without ssh).
        """
        import io
        import zipfile
        body, r = self._fetch(web_client, picker_root / "spectrum" / "BDT")
        assert r.status_code == 200
        assert r.data[:2] == b"PK", "not a zip"
        assert 'filename=BDT.zip' in r.headers["Content-Disposition"]
        with zipfile.ZipFile(io.BytesIO(r.data)) as zf:
            names = sorted(zf.namelist())
            assert names == ["BDT/.hidden", "BDT/water_spectra.spectra.json"], (
                f"member paths must ride under the folder's name: {names}")
            assert zf.read("BDT/water_spectra.spectra.json") \
                == b'{"schema_version": 2}\n', "bytes must survive verbatim"
        assert body["name"] == "BDT.zip"
        assert body["files"] == 2 and body["skipped"] == 0
        # THE LENGTH IS EXACT, before a byte is sent: what the page shows
        # is what arrives, and the browser can tell a cut download.
        assert body["bytes"] == len(r.data) == int(r.headers["Content-Length"])

    def test_the_token_is_single_use(self, web_client, picker_root):
        """The temp file goes with the response, so a replayed token
        must be refused by name rather than fail on a missing file."""
        pre = self._prepare(web_client, picker_root / "spectrum" / "BDT")
        token = pre.get_json()["token"]
        first = web_client.get("/api/files/download_zip",
                               query_string={"token": token})
        assert first.status_code == 200
        again = web_client.get("/api/files/download_zip",
                               query_string={"token": token})
        assert again.status_code == 404
        assert "already downloaded" in again.get_json()["error"]

    def test_an_unknown_token_is_refused(self, web_client, picker_root):
        """A token the server never issued being answered with anything but a
        refusal: a guessed or ignored token is a read of an arbitrary archive.

        `web-api.md` § 4 -- the archive is streamed BY TOKEN, single-use.
        """
        r = web_client.get("/api/files/download_zip",
                           query_string={"token": "deadbeef"})
        assert r.status_code == 404
        assert r.get_json()["ok"] is False

    def test_the_projects_root_itself_is_refused(self, web_client, picker_root):
        """Zipping `projects/` itself: every project on the machine compressed
        inside one request thread -- both a denial of service and an archive
        nobody asked for.

        `web-api.md` § 4 and § 1a (the three-second rule); the message must say
        what was refused.
        """
        r = self._prepare(web_client, picker_root)
        assert r.status_code == 400
        assert "refusing to zip a projects root" in r.get_json()["error"]

    def test_a_file_names_the_single_file_door(self, web_client, picker_root):
        """A single file answered with a one-member zip: the user asked for the
        file and gets an archive to unpack. The refusal must NAME
        `/api/files/download`, or the sidebar has nowhere to send them.

        `web-api.md` § 4 (`/api/files/download` is the single-file door).
        """
        r = self._prepare(web_client, picker_root / "water.xyz")
        assert r.status_code == 400
        assert "/api/files/download" in r.get_json()["error"]

    def test_missing_is_a_404(self, web_client, picker_root):
        """A missing directory answered with an empty archive: the far machine
        receives a valid zip with nothing in it and the user finds out after
        the transfer.

        `web-api.md` § 1 status table.
        """
        r = self._prepare(web_client, picker_root / "spectrum" / "nope")
        assert r.status_code == 404

    def test_symlinks_escape_skipped_inside_followed(self, web_client, picker_root):
        """Two failures in opposite directions. A symlink pointing OUT of the
        tree, if followed, exports whatever it names (`/etc/hostname` here); an
        inside-the-tree symlink, if skipped or stored as a link, leaves the far
        machine unpacking a dangling name where a real file's bytes are needed.
        `skipped` is what tells the user something was left behind.

        `web-api.md` § 4 (the zip row) and § 2.1; user, 2026-08-29.
        """
        import io
        import zipfile
        d = picker_root / "spectrum" / "linked"
        d.mkdir()
        (d / "real.txt").write_text("kept\n")
        (d / "escape").symlink_to("/etc/hostname")          # outside -> skip
        (d / "warm").symlink_to(picker_root / "water.xyz")  # inside -> follow
        body, r = self._fetch(web_client, d)
        assert r.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r.data)) as zf:
            names = sorted(zf.namelist())
            assert "linked/real.txt" in names
            assert "linked/warm" in names, (
                "an inside-the-tree symlink is a warm file -- the target "
                "machine needs its BYTES, so it must be followed")
            assert "linked/escape" not in names, (
                "a symlink escaping the root must never enter the archive")
            assert zf.read("linked/warm").startswith(b"3\n"), (
                "the followed link must carry the target's real content")
        assert body["skipped"] == 1

    def test_storage_never_enters_an_archive(self, web_client, picker_root):
        """User 2026-08-28 (*a clean run structure*), extended
        2026-08-29 (*a pure execution dir*): the archive carries the
        folder as it stands NOW.  Three storage subtrees stay out --
        the workspace store, and a checkpoint folder's git repo and
        its large-binary archive -- while ordinary run files, engine
        restart files included, ride along.

        Not through ``git archive``: a checkpoint keeps big files OUT
        of git on purpose (they live in .binsnapshots), so a git export
        would drop exactly the heavy outputs the far machine needs.
        """
        import io
        import zipfile
        d = picker_root / "spectrum" / "BDT"
        (d / ".molbuilder_workspace" / "states").mkdir(parents=True)
        (d / ".molbuilder_workspace" / "states" / "tab.json").write_text("{}\n")
        (d / ".git" / "objects").mkdir(parents=True)
        (d / ".git" / "objects" / "ab12").write_bytes(b"history\n")
        (d / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        (d / ".binsnapshots").mkdir()
        (d / ".binsnapshots" / "big.DM.zst").write_bytes(b"snapshot\n")
        (d / "run.DM").write_bytes(b"restart\n")
        body, r = self._fetch(web_client, d)
        assert r.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r.data)) as zf:
            names = zf.namelist()
        for storage in (".molbuilder_workspace", ".git", ".binsnapshots"):
            assert not any(storage in n for n in names), (
                f"{storage} leaked into the archive: {names}")
        assert "BDT/run.DM" in names, (
            "an engine restart file is run data -- the far machine needs it")
        assert "BDT/.hidden" in names, (
            "only STORAGE is excluded, not every dotfile")
        assert sorted(body["excluded"]) == [
            ".binsnapshots", ".git", ".molbuilder_workspace"]
        left = {l["what"]: (l["files"], l["bytes"]) for l in body["left_out"]}
        assert left[".git"] == (2, len(b"history\n")
                                + len(b"ref: refs/heads/main\n"))
        assert left[".binsnapshots"] == (1, len(b"snapshot\n"))
        for e in (".git", ".binsnapshots", ".molbuilder_workspace"):
            assert f"--exclude={e}" in body["rsync"], body["rsync"]

    def test_an_engines_scratch_is_left_out_and_counted(self, web_client,
                                                       picker_root):
        """A device run's leads' Green's functions -- tens of GiB each,
        recomputed by every run -- carried into the archive: the 2026-10-20
        download of a 200 GB calculation, 98 GB of it these.  Left out by
        the one answer the checkpoint asks (`warmfiles.is_scratch`), counted
        in what the page shows, and named in the `rsync` line's exclusions
        (`projects.md` § 4)."""
        import io
        import zipfile
        from molbuilder.warmfiles import scratch_families
        d = picker_root / "spectrum" / "device"
        (d / "run-0" / "tsgf").mkdir(parents=True)
        (d / "run-0" / "tsgf" / "AuBDT.v0.TSGFL").write_bytes(b"x" * 64)
        (d / "run-0" / "tsgf" / "AuBDT.v0.TSGFR").write_bytes(b"y" * 32)
        (d / "run-0" / "AuBDT.TSDE").write_bytes(b"density\n")
        body, r = self._fetch(web_client, d)
        assert r.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r.data)) as zf:
            names = zf.namelist()
        assert names == ["device/run-0/AuBDT.TSDE"], names
        left = {l["what"]: (l["files"], l["bytes"]) for l in body["left_out"]}
        assert left["an engine's scratch"] == (2, 96)
        for family in scratch_families():
            assert family in body["rsync"], body["rsync"]

    def test_a_file_that_shrank_cuts_the_download(self, web_client, picker_root):
        """A file shorter when it is read than when it was sized, sent as a
        whole archive: the far machine unpacks a zip missing bytes and nobody
        is told.  The stream ends short of its stated length instead, so the
        browser reads the download as failed (`projects.md` § 4)."""
        d = picker_root / "spectrum" / "shrinks"
        d.mkdir()
        (d / "big.bin").write_bytes(b"z" * 4096)
        pre = self._prepare(web_client, d).get_json()
        (d / "big.bin").write_bytes(b"z" * 100)
        r = web_client.get("/api/files/download_zip",
                           query_string={"token": pre["token"]})
        try:
            got = len(r.get_data())
        except OSError as exc:
            assert "shorter" in str(exc)
        else:
            assert got < int(r.headers["Content-Length"])

    def test_a_current_big_result_rides_even_when_snapshotted(
            self, web_client, picker_root):
        """The exclusion is by DIRECTORY, never by size or suffix
        (user, 2026-08-29: *we don't want to lose the big result
        files*).  A checkpointed run has its heavy outputs in TWO
        places -- the live file in the run directory, and copies under
        .binsnapshots keyed by state.  The live one is current result
        and must travel; the copies are history and must not."""
        import io
        import zipfile
        d = picker_root / "spectrum" / "BDT"
        heavy = b"density-matrix bytes\n" * 500
        (d / "siesta.DM").write_bytes(heavy)
        snap = d / ".binsnapshots" / "a1b2c3"
        snap.mkdir(parents=True)
        (snap / "siesta.DM").write_bytes(b"an OLDER density matrix\n")
        _body, r = self._fetch(web_client, d)
        with zipfile.ZipFile(io.BytesIO(r.data)) as zf:
            names = zf.namelist()
            assert "BDT/siesta.DM" in names, (
                "the CURRENT big result was dropped -- the far machine "
                "would restart from nothing")
            assert zf.read("BDT/siesta.DM") == heavy, (
                "the archived copy shadowed the live file")
        assert not any(".binsnapshots" in n for n in names), (
            "the snapshot history rode along after all")


def test_a_files_stat_says_its_size_and_the_largest_read_in_words(
        web_client, picker_root):
    """`web-api.md`, `/api/files/stat`: a file's size and the largest single
    read the server gives, each as a number and in the one spelling of a
    file's size (`units.size_words`) -- what the sidebar and the preview
    draw.  THE FAILURE IT CATCHES: a page wording bytes its own way, or
    holding its own copy of the read limit."""
    (picker_root / "P").mkdir(parents=True, exist_ok=True)
    f = picker_root / "P" / "notes.txt"
    f.write_bytes(b"x" * 17_800)
    said = web_client.get("/api/files/stat", query_string={"path": str(f)}).get_json()
    assert said.get("size_words") == "17.4 KiB", said
    assert said.get("read_max_bytes") == 16 * 1024 * 1024, said
    assert said.get("read_max_words") == "16.0 MiB", said


def test_every_page_header_states_the_rules_its_sentences_compose_from(web_client):
    """`web/projects.md` § 5, the helpers' table; `web/workspace.md` § 9.1:
    the page header carries the server's rules every sentence about them
    composes from -- the sidecar's suffix and the name rule in words -- and
    the Molbuilder page's status line the store's window of saves.  THE
    FAILURE IT CATCHES: a header without the values a page's sentences
    read."""
    import re
    from molbuilder.runfiles import SIDECAR_SUFFIX
    from molbuilder.web.blueprints.workspace_storage import _STATE_WINDOW
    html = web_client.get("/molbuilder").get_data(as_text=True)
    header = re.search(r'<header class="app-header"[^>]*>', html).group(0)
    assert f'data-sidecar-suffix="{SIDECAR_SUFFIX}"' in header, header
    # the name rule in the chapter's words (`web/projects.md` § 5)
    assert 'data-name-words="letters, digits, _ and -"' in header, header
    status = re.search(r'<p id="edit-status"[^>]*>', html).group(0)
    assert f'data-state-window="{_STATE_WINDOW}"' in status, status

