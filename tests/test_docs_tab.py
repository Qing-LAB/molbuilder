"""Documents tab — the read-only docs/*.md reader (blueprints/docs.py).

Pins: /api/docs/toc groups every docs/*.md; /api/docs/read returns one doc's
text + H1 title; the path-safety gate rejects traversal / non-.md /
outside-docs paths (the same defence-in-depth class as the files blueprint, on a
different, read-only root); and the four indexes built from the code
(`web/tabs.md` § 5.6) hold a row for every thing they list.

The blueprint serves the ``docs/`` tree plus the explicitly whitelisted root
README and LICENSE; all other paths outside ``docs/`` are rejected.
"""
from __future__ import annotations

import json

import pytest


def test_toc_returns_each_document_once(web_client, tmp_path, monkeypatch):
    """A live-edited toc.json must not make duplicate sidebar entries.

    Read from a copy of the tree: the route writes a document it finds
    unlisted into `toc.json`, and the checkout is not the suite's to write
    (conftest, *the suite leaves your checkout alone*)."""
    import shutil
    from molbuilder.web.blueprints import docs as docs_bp
    copy = tmp_path / "docs"
    shutil.copytree(docs_bp._docs_root(), copy)
    monkeypatch.setattr(docs_bp, "_docs_root", lambda: copy)
    tree = web_client.get("/api/docs/toc").get_json()["tree"]
    paths = []

    def collect(nodes):
        for node in nodes:
            if "path" in node:
                paths.append(node["path"])
            collect(node.get("children", []))

    collect(tree)
    assert len(paths) == len(set(paths))


def test_toc_build_survives_readonly_docs(tmp_path):
    """A read-only docs/ (site-packages install, hardened deploy) must
    not take the sidebar down: the repaired tree is served from memory
    and the persist is silently skipped."""
    import os as _os
    from molbuilder.persist import read_json
    from molbuilder.web.blueprints.docs import _build_toc_tree

    (tmp_path / "process").mkdir()
    (tmp_path / "process" / "code-audit.md").write_text(
        "# Code audit\n", encoding="utf-8")
    toc_path = tmp_path / "toc.json"
    toc_path.write_text(json.dumps({"tree": [{
        "label": "Process",
        "children": [{"path": "process/code-audit.md"},
                     {"path": "process/missing.md"}],   # needs repair
    }]}), encoding="utf-8")
    before = toc_path.read_text(encoding="utf-8")

    _os.chmod(tmp_path, 0o555)
    try:
        tree = _build_toc_tree(tmp_path, read_json(toc_path))  # must not raise
    finally:
        _os.chmod(tmp_path, 0o755)
    assert [n["path"] for n in tree[0]["children"]] == [
        "process/code-audit.md"]              # repaired in memory...
    assert toc_path.read_text(encoding="utf-8") == before   # ...file kept


def test_toc_endpoint_tolerates_corrupt_json(web_client, tmp_path, monkeypatch):
    """A corrupt toc.json degrades to the empty-tree fallback, not a 500."""
    (tmp_path / "toc.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr("molbuilder.web.blueprints.docs._docs_root",
                        lambda: tmp_path)
    r = web_client.get("/api/docs/toc")
    assert r.status_code == 200
    body = r.get_json()
    assert body["ok"] is True and body["tree"] == []
    assert "toc.json" in body.get("note", "")


# --------------------------------------------------------------------- #
#  /api/docs/img — containment to docs/img/ + image-only                #
# --------------------------------------------------------------------- #


def test_img_serves_an_image_under_docs_img(web_client, tmp_path, monkeypatch):
    """An image in ``docs/img/`` is served as its own bytes.  THE SILENT
    FAILURE: every picture in a document broken while each refusal below still
    holds.  A file of the test's own, so no picture of the real tree is needed."""
    png = b"\x89PNG\r\n\x1a\n" + b"\0" * 8
    (tmp_path / "img").mkdir(parents=True)
    (tmp_path / "img" / "a.png").write_bytes(png)
    monkeypatch.setattr("molbuilder.web.blueprints.docs._docs_root",
                        lambda: tmp_path)
    r = web_client.get("/api/docs/img/a.png")
    assert r.status_code == 200
    assert r.data == png


@pytest.mark.parametrize("bad", [
    "../design.md",                   # docs/ file OUTSIDE img/ (the old hole)
    "../toc.json",                    # ditto — served pre-hardening
])
def test_img_rejects_paths_outside_docs_img(web_client, bad):
    r = web_client.get("/api/docs/img/" + bad)
    assert r.status_code == 400


def test_img_rejects_non_image_files(web_client, tmp_path, monkeypatch):
    (tmp_path / "img").mkdir(parents=True)
    (tmp_path / "img" / "note.txt").write_text("hi", encoding="utf-8")
    monkeypatch.setattr("molbuilder.web.blueprints.docs._docs_root",
                        lambda: tmp_path)
    r = web_client.get("/api/docs/img/note.txt")
    assert r.status_code == 400
    assert "not an image" in r.get_json()["error"]


def test_img_missing_file_is_404(web_client):
    assert web_client.get("/api/docs/img/nope.png").status_code == 404


# --------------------------------------------------------------------- #


def test_read_returns_text_and_h1_title(web_client, tmp_path, monkeypatch):
    """One document's text, titled by its first Markdown H1.  THE SILENT
    FAILURE: a document shown under its file name.  A document of the test's
    own, so an edit of the real tree's words never reddens this."""
    text = "# The title of it\n\nThe body of it.\n"
    (tmp_path / "a.md").write_text(text, encoding="utf-8")
    monkeypatch.setattr("molbuilder.web.blueprints.docs._docs_root",
                        lambda: tmp_path)
    r = web_client.get("/api/docs/read?path=a.md").get_json()
    assert r["ok"] is True
    assert r["path"] == "a.md"
    assert r["title"] == "The title of it"
    assert r["text"] == text


def test_read_returns_root_readme_and_license(web_client):
    """The two whitelisted root-document entries are readable in the tab.
    THE FAILURE: either answering an error when the tab opens it."""
    readme = web_client.get("/api/docs/read?path=../README.md").get_json()
    assert readme["ok"] is True
    assert readme["path"] == "../README.md"
    assert readme["text"].strip()

    license_doc = web_client.get("/api/docs/read?path=../LICENSE").get_json()
    assert license_doc["ok"] is True
    assert license_doc["path"] == "../LICENSE"
    assert license_doc["text"].strip()


@pytest.mark.parametrize("bad", [
    "../molbuilder/cli.py",           # escape docs/ upward
    "../../etc/passwd",               # deeper escape
    "../molbuilder.json",          # upward escape to a secret-bearing file
    "nope.md",                        # missing file
    "README",                         # no .md suffix
    "",                               # empty
])
def test_read_rejects_unsafe_or_invalid_paths(web_client, bad):
    r = web_client.get("/api/docs/read?path=" + bad)
    assert r.status_code in (400, 404)
    assert r.get_json()["ok"] is False


def test_read_rejects_a_real_file_outside_docs_via_traversal(web_client):
    """A path that resolves to a real, readable file OUTSIDE docs/ must still
    be refused (the escape check, not just existence)."""
    r = web_client.get("/api/docs/read?path=../pyproject.toml")
    assert r.status_code == 400
    assert r.get_json()["ok"] is False


def test_a_new_archive_doc_appears_once_on_the_FIRST_render(tmp_path):
    """The render after a new document lands must already be correct.

    **This bug erased its own evidence, which is why it survived.** Adding a
    `docs/archive/*.md` made it render TEN times; the builder then persisted the
    tidied tree, so every later render was clean and nothing was ever visibly
    wrong. Measured 2026-09-08: call 1 gave 230 paths with the new file ×10,
    call 2 gave 221 and clean.

    Two causes, either of which alone reproduces it: this test takes the second,
    `test_two_groups_over_one_directory_do_not_each_append_it` the first:

    * `_toc_paths` was computed once from the original tree and never updated as
      entries were appended, so every directory node resolving to the same
      directory appended the same unlisted file.
    * `domain_dir` came from `path.split("/")[0]` — the FIRST component — so
      each nested group resolved to its top-level ancestor. Ten sidebar groups
      resolved to `archive`, which was the multiplier.

    Asserting the FIRST call is the whole point: asserting the second passes
    against the bug.
    """
    from molbuilder.persist import read_json
    from molbuilder.web.blueprints.docs import _build_toc_tree
    # A TREE OF THE TEST'S OWN, its groups nested inside the Archive as the
    # cause needs: the door's work, whatever the repository lists.
    root = tmp_path / "docs"
    groups = []
    for name in ("reviews", "plans", "audits"):
        (root / "archive" / name).mkdir(parents=True)
        (root / "archive" / name / "old.md").write_text("# Old\n",
                                                        encoding="utf-8")
        groups.append({"label": name,
                       "children": [{"path": f"archive/{name}/old.md"}]})
    (root / "toc.json").write_text(json.dumps(
        {"tree": [{"label": "Archive", "children": groups}]}),
        encoding="utf-8")
    (root / "archive" / "9999-01-01-brand-new.md").write_text(
        "# Brand new\n", encoding="utf-8")

    def paths_of():
        out = []

        def collect(nodes):
            for n in nodes:
                if "path" in n:
                    out.append(n["path"])
                collect(n.get("children", []))
        collect(_build_toc_tree(root, read_json(root / "toc.json")))
        return out

    first = paths_of()
    assert first.count("archive/9999-01-01-brand-new.md") == 1, (
        f"a new archive doc appears "
        f"{first.count('archive/9999-01-01-brand-new.md')}x in the FIRST "
        f"render (should be 1)")
    assert len(first) == len(set(first)), (
        "duplicates in the first render: "
        + repr(sorted({p for p in first if first.count(p) > 1})))
    # ...and it stays right, which the old code also managed.
    assert paths_of() == first


@pytest.mark.parametrize("new, nested_under", [
    ("engines/brand-new.md", None),
    ("engines/transport-brand-new.md", "engines/transport.md"),
], ids=["in-a-domain", "named-for-its-parent"])
def test_the_route_regenerates_the_index_as_documents_come_and_go(
        web_client, tmp_path, monkeypatch, new, nested_under):
    """`web/tabs.md` § 5.3: `GET /api/docs/toc` is the door that keeps
    `toc.json`.  A document dropped in a domain is on the tree at the first
    answer, under its parent where its name says so, and written back; gone,
    it is off both.  What the file lists is that door's to keep, so no test
    reads the checkout's: a silent failure here is a document no sidebar
    shows, or an entry pointing at nothing."""
    from molbuilder.persist import read_json
    from molbuilder.web.blueprints import docs as docs_bp
    # A TREE OF THE TEST'S OWN: the door's work, whatever the repository lists.
    root = tmp_path / "docs"
    (root / "engines").mkdir(parents=True)
    (root / "engines" / "transport.md").write_text("# Transport\n",
                                                   encoding="utf-8")
    (root / "toc.json").write_text(json.dumps({"tree": [
        {"label": "Engines",
         "children": [{"path": "engines/transport.md"}]}]}), encoding="utf-8")
    monkeypatch.setattr(docs_bp, "_docs_root", lambda: root)

    def paths_in(nodes):
        for node in nodes:
            if "path" in node:
                yield node["path"]
            yield from paths_in(node.get("children", []))

    def node_of(nodes, path):
        for node in nodes:
            if node.get("path") == path:
                return node
            got = node_of(node.get("children", []), path)
            if got is not None:
                return got
        return None

    (root / new).write_text("# Brand new\n", encoding="utf-8")
    tree = web_client.get("/api/docs/toc").get_json()["tree"]
    assert list(paths_in(tree)).count(new) == 1
    if nested_under:
        assert new in list(paths_in(node_of(tree, nested_under)["children"]))
    assert new in paths_in(read_json(root / "toc.json")["tree"])
    (root / new).unlink()
    tree = web_client.get("/api/docs/toc").get_json()["tree"]
    assert new not in paths_in(tree)
    assert new not in paths_in(read_json(root / "toc.json")["tree"])


def test_two_groups_over_one_directory_do_not_each_append_it(tmp_path):
    """Two sidebar groups may curate the SAME folder — a legitimate shape.

    `docs/toc.json` is hand-curated, so splitting one directory across two
    labelled groups ("Recent" / "Older") is an ordinary thing to write. Both
    groups then resolve to the same directory, and an unlisted file in it is
    discovered by each — appearing twice.

    **This is the case the shipped tree does not currently contain**, which is
    why it needs its own fixture: reverting the `_toc_paths.update(...)` guard
    leaves every other test in this file green (measured 2026-09-08). Without
    this test that line would be unproven, and unproven code is either wrong or
    unnecessary.
    """
    import json
    from molbuilder.persist import read_json
    from molbuilder.web.blueprints.docs import _build_toc_tree
    root = tmp_path / "docs"
    (root / "notes").mkdir(parents=True)
    for name in ("alpha.md", "beta.md", "unlisted.md"):
        (root / "notes" / name).write_text(f"# {name}\n", encoding="utf-8")
    (root / "toc.json").write_text(json.dumps({"tree": [
        {"label": "Recent", "children": [{"path": "notes/alpha.md"}]},
        {"label": "Older",  "children": [{"path": "notes/beta.md"}]},
    ]}), encoding="utf-8")

    paths = []

    def collect(nodes):
        for n in nodes:
            if "path" in n:
                paths.append(n["path"])
            collect(n.get("children", []))
    collect(_build_toc_tree(root, read_json(root / "toc.json")))

    assert paths.count("notes/unlisted.md") == 1, (
        f"an unlisted file in a directory curated by TWO groups was appended "
        f"{paths.count('notes/unlisted.md')}x — `_toc_paths` is not growing "
        f"as entries are added")
    assert len(paths) == len(set(paths)), f"duplicates: {paths}"


# --------------------------------------------------------------------- #
#  The indexes -- built from the code each time one is read (§ 5.6)    #
# --------------------------------------------------------------------- #

def _rows(text: str) -> dict:
    """Every row of an index's tables, by the thing it names -- its first
    cell's code span -- with its cells."""
    import re
    out = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.split("|")]
        named = re.match(r"`([^`]+)`", cells[1]) if len(cells) > 2 else None
        if named:
            out[named.group(1).replace("&lt;", "<").replace("&gt;", ">")] = (
                cells[1:-1])
    return out


def _routes(app):
    return {r.rule for r in app.url_map.iter_rules() if r.endpoint != "static"}


def _modules(app):
    # The package's modules -- the notebooks it ships, a marimo form a `.py`
    # each, are a person's notebooks, no module (`job-contracts.md` § 2.5).
    from molbuilder import repo_root
    from molbuilder.projects import shipped_examples_dir
    pkg = repo_root() / "molbuilder"
    examples = shipped_examples_dir()
    return {".".join(q for q in p.relative_to(pkg).with_suffix("").parts
                     if q != "__init__") or "molbuilder"
            for p in pkg.rglob("*.py") if "__pycache__" not in p.parts
            and examples not in p.parents}


def _files(app):
    from molbuilder.runfiles import ENGINE_FILES, WRITTEN, shown_file
    return {shown_file(r) for r in (*WRITTEN, *ENGINE_FILES)}


def _references(app):
    from molbuilder import constants
    from molbuilder.references import known_keys
    return ({n for n in vars(constants) if n.isupper()} | set(known_keys()))


@pytest.mark.parametrize("name, things", [
    ("routes", _routes), ("modules", _modules), ("files", _files),
    ("references", _references),
], ids=["routes", "modules", "files", "references"])
def test_each_index_holds_a_row_for_every_thing_it_lists(web_client, name,
                                                         things):
    """`web/tabs.md` § 5.6: each index, read as a document, holds one row
    for every thing it lists -- every route the server answers, every module
    of the package, every file of the run-file catalogue, every constant and
    every bibliography entry.  The silent failure: an index built from a
    list that is not the code's, missing what was added since."""
    got = web_client.get(f"/api/docs/read?path=index/{name}.md")
    assert got.status_code == 200, got.get_json()
    missing = things(web_client.application) - set(_rows(got.get_json()["text"]))
    assert not missing, sorted(missing)


def _title_of(key):
    from molbuilder.references import citation_for
    return citation_for(key)["title"]


@pytest.mark.parametrize("name, thing, column, said", [
    # A LAYER, as `architecture.md` § 3 places it: its L1 index, its L3
    # sentence, every other L2.
    ("modules", "structure", 1, lambda: "L1"),
    ("modules", "web.app", 1, lambda: "L3"),
    ("modules", "transport.record", 1, lambda: "L2"),
    # A CITATION, by its title, as the bibliography's reader gives it.
    ("references", "Brandbyge2002", 1, lambda: _title_of("Brandbyge2002")),
    # A WEB PAGE, by its address, as a paper by its DOI (`web/tabs.md`'s
    # References row; the address the bibliography's own).
    ("references", "SiestaOptical2021", 3, lambda: (
        "[docs.siesta-project.org](https://docs.siesta-project.org/projects/"
        "siesta/en/school-2021/tutorials/optical-properties)")),
], ids=["an-L1-module", "an-L3-module", "an-L2-module", "a-citation",
        "a-web-page-citation"])
def test_an_index_row_says_what_its_owner_says(web_client, name, thing, column,
                                                said):
    """`web/tabs.md` § 5.6: a row's cells are its owner's -- a module's
    layer by `architecture.md` § 3's rule, a citation's title by its
    bibliography entry.  The silent failure: a row that names its thing and
    says nothing true of it, a column read from a field its owner never
    gives."""
    text = web_client.get(f"/api/docs/read?path=index/{name}.md").get_json()["text"]
    assert _rows(text)[thing][column] == said(), _rows(text)[thing]


def test_the_references_index_names_a_chapter_citing_a_key_in_a_list(
        tmp_path):
    """`web/tabs.md` § 5.6: a bibliography entry's row names the chapters
    that cite it -- a key cited in a list, ``[Head1997, LiJensen2002]``,
    among them (`references.cited_keys`).  THE SILENT FAILURE: the index
    calling a key cited only in a list cited by nothing."""
    from molbuilder.web import doc_indexes as D
    docs = tmp_path / "docs"
    (docs / "science").mkdir(parents=True)
    (docs / "science" / "only.md").write_text(
        "The block Hessian [Head1997, LiJensen2002] of the free atoms.\n")
    text = D.compose(D.index_of("index/references.md"), None, docs)
    row = next(line for line in text.splitlines()
               if line.startswith("| `LiJensen2002`"))
    assert "science/only.md" in row.split("|")[-2], row


def test_the_indexes_folder_holds_the_four_before_the_archive(
        web_client, tmp_path, monkeypatch):
    """`web/tabs.md` § 5.6: the sidebar's Indexes folder, the server's own,
    holds the four indexes, each a document the tab opens; the archive
    stays last.  The silent failure: indexes no sidebar shows.  Read from a
    copy of the tree: the route writes a document it finds unlisted into
    `toc.json` (§ 5.3), and the checkout is not the suite's to write."""
    import shutil
    from molbuilder.web.blueprints import docs as docs_bp
    copy = tmp_path / "docs"
    shutil.copytree(docs_bp._docs_root(), copy)
    monkeypatch.setattr(docs_bp, "_docs_root", lambda: copy)
    tree = web_client.get("/api/docs/toc").get_json()["tree"]
    labels = [n.get("label") for n in tree]
    folder = tree[labels.index("Indexes")]
    assert [c["path"] for c in folder["children"]] == [
        "index/routes.md", "index/modules.md", "index/files.md",
        "index/references.md"]
    if "Archive" in labels:
        assert labels.index("Indexes") == labels.index("Archive") - 1
    for c in folder["children"]:
        read = web_client.get(f"/api/docs/read?path={c['path']}").get_json()
        assert read["ok"] and read["title"] == c["label"], read
