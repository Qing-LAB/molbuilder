"""The notebook through molbuilder's own port -- `web/jupyter.md` § 2, § 3.4
and § 6 -- on the road: `molbuilder serve start`, `molbuilder jupyter start`,
`molbuilder serve restart`, and a real browser on molbuilder's one port.

The silent failures: a JupyterLab tab that hides a notebook it could show --
the tab framed Jupyter on a port of its own and covered a working frame with
"cannot reach it" when its own check was blocked by the page's security
policy (every version from 2026-09-15, measured 2026-10-17); a kernel
listening on a network port; and a notebook left running on code its server
no longer runs.  Read in the browser and through the pass-through: the tab
frames JupyterLab from the page's own origin and a cell run in it answers
`2` -- over HTTP and over HTTPS, the kernel's WebSocket carried by
molbuilder's port; the notebook's own port answering this machine only; a
restart of the server stopping its notebook; and a tab beside Lab
(`jupyter.md` § 4.4) -- its page drawn with no banner or line of its own, the
line following the layout, neither frame reloaded by it, its boundary,
dragged across Lab, ending where it is let go, and Lab still shown when a
tab beside it could not load.

Run where the opt-in `molbuilder-jupyternb` env is installed; skipped
elsewhere.
"""
from __future__ import annotations

import json
import os
import socket
import ssl
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

from support.sidebar import WAIT_MS
from support.tooling import needs


pytestmark = needs("molbuilder-jupyternb")

_REPO = Path(__file__).resolve().parents[1]

#: A self-signed certificate is what the HTTPS stack serves; the test's own
#: requests trust it as the browser is told to.
_TRUSTING = ssl.create_default_context()
_TRUSTING.check_hostname = False
_TRUSTING.verify_mode = ssl.CERT_NONE


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args):
    """The browser trusts the HTTPS stack's self-signed certificate."""
    return {**browser_context_args, "ignore_https_errors": True}


def _molbuilder(env, log, *words, timeout=120):
    """One `molbuilder` verb, as a person types it, in this test's own
    configuration -- ``(return code, what it said)``.  Its output goes to
    ``log``, a FILE: `serve start` detaches a server that keeps what it was
    handed, and a pipe held open would never end."""
    with open(log, "a") as out:
        start = out.tell()
        rc = subprocess.run([sys.executable, "-m", "molbuilder", *words],
                            cwd=_REPO, env=env, stdout=out,
                            stderr=subprocess.STDOUT, timeout=timeout,
                            ).returncode
    with open(log) as said:
        said.seek(start)
        return rc, said.read()


def _ask(url, *, method="GET", body=None):
    """``(status, body)`` of one request to molbuilder -- no token: the
    pass-through presents the notebook's own (`jupyter.md` § 2)."""
    req = urllib.request.Request(
        url, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"} if body else {})
    with urllib.request.urlopen(req, timeout=30, context=_TRUSTING) as r:
        return r.status, r.read()


def _status(base):
    return json.loads(_ask(f"{base}/api/jupyter/status")[1])


def _until(ask, *, within_s, what, evidence=None):
    """``ask()`` until it answers truthily, or fail naming ``what`` -- with
    what ``evidence()`` says, when given: a wait that ends in a failure
    keeps the reason it has."""
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        try:
            answer = ask()
        except OSError:
            answer = None
        if answer:
            return answer
        time.sleep(0.5)
    pytest.fail(f"{what} within {within_s} s"
                + (f"\n{evidence()}" if evidence else ""))


@contextmanager
def _stack(root: Path, scheme: str):
    """molbuilder started as a person starts it -- `serve start`, over
    ``scheme``, then `jupyter start` -- with a configuration, state,
    projects tree and notebook home of its own: no sign-in, on loopback,
    where this machine's browser may control the notebook (`jupyter.md`
    § 6).  Yields its address and its environment; `serve stop` takes both
    down after, and says so."""
    from support.live_server import free_serve_port
    cfg, run = root / "cfg", root / "run"
    for d in (cfg, run):
        d.mkdir(mode=0o700)
    projects = root / "projects"
    projects.mkdir()
    (cfg / "molbuilder.json").write_text(
        json.dumps({"paths": {"projects": str(projects)}}))
    (cfg / "molbuilder.json").chmod(0o600)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MOLBUILDER_")}
    env.update(MOLBUILDER_CONFIG_DIR=str(cfg), XDG_RUNTIME_DIR=str(run),
               XDG_STATE_HOME=str(root / "state"),
               IPYTHONDIR=str(root / "ipython"),
               JUPYTER_RUNTIME_DIR=str(root / "jupyter-runtime"),
               JUPYTER_DATA_DIR=str(root / "jupyter-data"))
    tls = []
    if scheme == "https":
        cert, key = root / "cert.pem", root / "key.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048",
                        "-nodes", "-days", "1", "-subj", "/CN=127.0.0.1",
                        "-keyout", str(key), "-out", str(cert)],
                       check=True, capture_output=True)
        tls = ["--cert", str(cert), "--key", str(key)]
    port = free_serve_port()
    base = f"{scheme}://127.0.0.1:{port}"
    log = root / "verbs.log"
    try:
        rc, said = _molbuilder(env, log, "serve", "start", "--port",
                               str(port), *tls)
        assert rc == 0, said
        _until(lambda: _ask(f"{base}/api/health")[0] == 200,
               within_s=60, what="molbuilder answering")
        rc, said = _molbuilder(env, log, "jupyter", "start", "--port",
                               str(port))
        assert rc == 0, said

        def notebook_said():
            """The server's last status answer and the end of the
            notebook's own log (`config_dir.jupyter_log`, under this
            stack's state folder) and of the verbs."""
            from unittest import mock
            from molbuilder.config_dir import jupyter_log
            with mock.patch.dict(os.environ,
                                 {"XDG_STATE_HOME": env["XDG_STATE_HOME"]}):
                nb_log = jupyter_log(port)
            try:
                st = _status(base)
            except OSError as exc:
                st = f"unreadable: {exc}"
            nb = (nb_log.read_text(errors="replace")[-4000:]
                  if nb_log.is_file() else "(none written)")
            return (f"status: {st}\nverbs:\n{log.read_text()[-2000:]}\n"
                    f"notebook log {nb_log}:\n{nb}")

        _until(lambda: (lambda st: st["running"] and st["answering"])(
            _status(base)), within_s=180, what="the notebook answering",
            evidence=notebook_said)
        yield {"base": base, "port": port, "env": env, "log": log}
    finally:
        rc, said = _molbuilder(env, log, "serve", "stop", "--port",
                               str(port))
        assert rc == 0, said


@pytest.fixture(scope="module", params=["http", "https"])
def one_port(request, tmp_path_factory):
    with _stack(tmp_path_factory.mktemp(f"one-port-{request.param}"),
                request.param) as stack:
        yield stack


def test_the_tab_frames_the_notebook_from_its_own_origin_and_a_cell_answers(
        page, one_port):
    """`jupyter.md` § 2: the JupyterLab tab frames JupyterLab at
    ``/jupyter/`` on the page's own address, and a cell run in it answers --
    every request and the kernel's WebSocket carried by molbuilder's one
    port, the token presented by molbuilder and never by the page.

    MUTATIONS THIS MUST FAIL AGAINST: the frame pointed at Jupyter's own
    port (the page's origin no longer); the WebSocket not joined (the cell
    never answers); the token handed to the page (``?token=`` in the
    frame's address, or written into the page)."""
    base = one_port["base"]
    notebook = {"cells": [{"cell_type": "code", "execution_count": None,
                           "id": "one", "metadata": {}, "outputs": [],
                           "source": "1+1"}],
                "metadata": {"kernelspec": {"name": "python3",
                                            "display_name": "Python 3",
                                            "language": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    saved, _ = _ask(f"{base}/jupyter/api/contents/one.ipynb", method="PUT",
                    body={"type": "notebook", "content": notebook})
    assert saved in (200, 201), saved

    page.goto(f"{base}/jupyternb")
    lab = page.frame_locator("#nb-frame")
    lab.locator(".jp-LabShell").wait_for(timeout=90_000)
    framed = page.evaluate("document.getElementById('nb-frame').src")
    assert framed.startswith(f"{base}/jupyter/lab"), framed
    # THE TOKEN IS NEVER THE PAGE'S (`jupyter.md` § 2: *"molbuilder never
    # hands the browser the token -- not in its pages, not in the frame's
    # address"*): the notebook's own, read through its one reader in this
    # stack's runtime folder, is in neither.
    from unittest import mock
    from molbuilder.jupyter import read_runtime
    with mock.patch.dict(os.environ, {
            "XDG_RUNTIME_DIR": one_port["env"]["XDG_RUNTIME_DIR"]}):
        token = str(read_runtime(one_port["port"]).get("token") or "")
    assert token, "the stack's notebook states no token to look for"
    assert token not in framed, "the frame's address carries the token"
    assert token not in page.content(), "the page carries the token"

    page.evaluate("(u) => { document.getElementById('nb-frame').src = u; }",
                  f"{base}/jupyter/lab/tree/one.ipynb")
    cell = lab.locator(".jp-Notebook .jp-Cell .cm-content").first
    cell.wait_for(timeout=90_000)

    # THE CELL IS RUN ONCE THE KERNEL IS CONNECTED AND IDLE, as Jupyter
    # reports it through the pass-through: a cell run before then is
    # Lab's to queue or drop, and says nothing about the connection.
    def connected_and_idle():
        kernels = json.loads(_ask(f"{base}/jupyter/api/kernels")[1])
        return any(k.get("connections", 0) >= 1
                   and k.get("execution_state") == "idle" for k in kernels)
    _until(connected_and_idle, within_s=90,
           what="the notebook's kernel connected and idle")
    cell.click()
    page.keyboard.press("Shift+Enter")
    out = lab.locator(".jp-OutputArea-output").first
    out.wait_for(timeout=120_000)
    assert out.inner_text().strip() == "2", out.inner_text()


def test_the_notebooks_own_port_answers_this_machine_only(one_port):
    """`jupyter.md` § 2, § 6: *"Jupyter listens on `127.0.0.1` only"* -- its
    own port answers there, and every socket listening on it is bound to
    loopback, so no kernel is on a network port.  Read from the kernel's
    own table of this machine's sockets: a test makes no connection off
    loopback (`process/testing.md` § 2b).

    MUTATION THIS MUST FAIL AGAINST: Jupyter bound to every interface
    (``0.0.0.0`` or ``::``), or to this machine's outward address."""
    import ipaddress

    import psutil

    from molbuilder.jupyter import jupyter_port
    nb = jupyter_port(one_port["port"])
    with socket.create_connection(("127.0.0.1", nb), timeout=5):
        pass
    bound = sorted({c.laddr.ip for c in psutil.net_connections(kind="inet")
                    if c.status == psutil.CONN_LISTEN
                    and c.laddr and c.laddr.port == nb})
    assert bound, f"nothing listens on the notebook's port {nb}"
    assert all(ipaddress.ip_address(ip).is_loopback for ip in bound), bound


def test_a_restart_of_the_server_stops_its_notebook(tmp_path):
    """`jupyter.md` § 3.4: `serve restart` stops a running notebook -- a
    restart is how new code takes effect, and a notebook left running would
    be one the server no longer started -- and the server answers again.

    MUTATION THIS MUST FAIL AGAINST: the supervisor's restart leaving the
    notebook running."""
    with _stack(tmp_path, "http") as stack:
        base = stack["base"]
        rc, said = _molbuilder(stack["env"], stack["log"], "serve",
                               "restart", "--port", str(stack["port"]))
        assert rc == 0, said
        st = _until(lambda: (lambda s: s if not s["running"] else None)(
            _status(base)), within_s=60, what="the notebook stopped")
        assert st["answering"] is False, st


# --------------------------------------------------------------------- #
#  A tab beside Lab (`jupyter.md` § 4.4)                                #
# --------------------------------------------------------------------- #

#: The left frame, as the JupyterLab page sets it beside Lab: marked by the
#: name a page in it reads (`ui-contract.md` § 1, item 6).
_BESIDE = "iframe[data-beside-lab]"


def _framed_lab(page, base):
    """The JupyterLab page, opened with Lab framed in it (state 4)."""
    page.goto(f"{base}/jupyternb")
    page.frame_locator("#nb-frame").locator(".jp-LabShell").wait_for(
        timeout=90_000)


def _beside_path(page):
    """Where the left frame is, by its own address; ``None`` with none."""
    return page.evaluate(
        "(s) => { const f = document.querySelector(s);"
        " return f ? f.contentWindow.location.pathname : null; }", _BESIDE)


def _line(page):
    """What the tab line shows: the head's words, the tabs of the ribbon
    shown, and each link marked current, with its mark."""
    return page.evaluate("""() => {
        const nav = document.querySelector("nav.app-tabs");
        const words = (e) => e.textContent.trim();
        return {
          head: words(nav.querySelector(".app-tabs__head")),
          ribbon: [...nav.querySelectorAll(".app-tabs__ribbon")]
            .filter((r) => getComputedStyle(r).display !== "none")
            .map((r) => [...r.querySelectorAll("a")].map(words)),
          current: [...nav.querySelectorAll("a[aria-current]")]
            .map((a) => [words(a), a.getAttribute("aria-current")]),
        };
    }""")


def _group(name):
    """A group's tabs, by their words, as `TABS` declares them."""
    from molbuilder.web.tabs import TABS
    return [t["label"] for t in TABS if t["group"] == name]


def test_a_page_beside_lab_draws_no_banner_and_no_line_of_its_own(
        page, one_port):
    """A page shown beside Lab that draws its own banner and tab line puts a
    second line on screen, whose JupyterLab link frames Lab a second time
    (`web/ui-contract.md` § 1, item 6; `web/jupyter.md` § 4.4, *The page on
    the left*).  The first time beside, the left frame loads ``/``, the
    landing redirect to `TABS[0]`: the mark is read from the frame the page
    is in, so it holds past a redirect an address would not carry it
    through.

    Its projects drawer's button, at a drawer's width, covers none of it:
    the banner it lies over on a page standing alone is not drawn
    (`web/projects.md` § 4, *Layout*).

    MUTATIONS THIS MUST FAIL AGAINST: `lib/beside-lab.js` not loaded by the
    page head; the left frame not marked ``data-beside-lab``; no room left
    for the drawer's button beside Lab."""
    from molbuilder.web.tabs import TABS
    _framed_lab(page, one_port["base"])
    # The line holds the switch (`web/jupyter.md` § 4.4).
    assert page.locator("nav.app-tabs").get_by_role(
        "button", name="Split view").count() == 1, (
        "the layout's switch is not on the tab line")
    page.get_by_role("button", name="Split view").click()
    beside = page.frame_locator(_BESIDE)
    beside.locator("#molview-host").wait_for(timeout=WAIT_MS)
    assert _beside_path(page) == TABS[0]["path"]
    assert not beside.locator(".app-header").is_visible(), (
        "the page beside Lab draws its own banner")
    assert not beside.locator("nav.app-tabs").is_visible(), (
        "the page beside Lab draws its own tab line")
    assert page.locator(".app-header").is_visible()
    assert page.locator("nav.app-tabs").is_visible()
    # THE DRAWER'S BUTTON COVERS NOTHING: the left frame, half a 1280 px
    # window, is a drawer's width, and the banner the button lies over on a
    # page standing alone is not drawn here -- the page leaves it its room,
    # above every row it draws (the notifications', when one shows, too).
    drawn = page.locator(_BESIDE).element_handle().content_frame().evaluate(
        """() => {
          const shown = (e) => getComputedStyle(e).display !== "none";
          const button = document.querySelector(".ps-mobile-toggle");
          const rows = [...document.body.children].filter((e) => shown(e)
            && !["fixed", "absolute"].includes(getComputedStyle(e).position));
          return {shown: shown(button),
                  bottom: button.getBoundingClientRect().bottom,
                  first: Math.min(...rows.map(
                    (e) => e.getBoundingClientRect().top))};
        }""")
    assert drawn["shown"], "the frame beside Lab is no drawer's width"
    assert drawn["bottom"] <= drawn["first"], (
        "the drawer's button covers the page beside Lab")


def test_the_tab_line_follows_the_layout(page, tmp_path):
    """On JupyterLab's page the line must follow the layout -- beside, a tab
    chosen on the ribbon or in the menu opens on the left and the line names
    what the left frame shows; whole, or with Lab stopped, a tab chosen
    leaves the page -- or the person leaves Lab unasked, reads the wrong
    tab's name, or meets a line that opens nothing (`web/tabs.md` § 1;
    `web/jupyter.md` § 4.4, *The tab line follows the layout*).  The line is
    read as it is drawn, every ribbon not shown left out, and the left frame
    by its own address: the landing redirect and Back load it with no click
    on the line.

    Its own stack: it ends by stopping the notebook.

    MUTATIONS THIS MUST FAIL AGAINST: a tab chosen in the menu leading the
    page away; the hidden ribbons shown (no ``[hidden]`` guard); the line lit
    by the link clicked rather than by what the left frame shows; the line
    still opening tabs on the left once Lab is given the whole width, or
    once Lab is stopped; the layout's switch left on the line once Lab is
    stopped."""
    science, information = _group("Science"), _group("Information")
    with _stack(tmp_path, "http") as stack:
        base = stack["base"]
        _framed_lab(page, base)
        ribbon_tab = lambda words: page.locator(  # noqa: E731
            "nav.app-tabs .app-tabs__ribbon:not([hidden]) a", has_text=words)

        def shows(path, head, group, tab):
            """The left frame at ``path``, the line naming ``head``, its
            ribbon ``group``, ``tab`` current beside JupyterLab, and the
            page still JupyterLab's."""
            want = {"head": head, "ribbon": [group],
                    "current": [[tab, "true"], ["JupyterLab", "page"]]}
            _until(lambda: _beside_path(page) == path and _line(page) == want,
                   within_s=WAIT_MS / 1000, what=f"{tab} shown beside Lab",
                   evidence=lambda: f"{_beside_path(page)} {_line(page)}")
            assert page.url == f"{base}/jupyternb", page.url

        # Whole, as opened: the first group, none of its tabs lit.
        assert _line(page) == {"head": "Science", "ribbon": [science],
                               "current": [["JupyterLab", "page"]]}
        page.get_by_role("button", name="Split view").click()
        shows("/molbuilder", "Science", science, "Molbuilder")
        ribbon_tab("Structure optimization").click()
        shows("/structure-optimization", "Science", science,
              "Structure optimization")
        page.locator("nav.app-tabs .app-tabs__head").click()
        page.locator("nav.app-tabs .app-tabs__group > button",
                     has_text="Information").click()
        page.locator("nav.app-tabs .app-tabs__group-tabs a",
                     has_text="Results").click()
        shows("/results", "Information", information, "Results")
        page.evaluate("history.back()")
        shows("/structure-optimization", "Science", science,
              "Structure optimization")

        # Given the whole width, a tab chosen leaves the page.
        page.get_by_role("button", name="Full view").click()
        assert _beside_path(page) is None
        with page.expect_navigation():
            ribbon_tab("Molbuilder").click()
        assert page.url == f"{base}/molbuilder", page.url

        # With Lab stopped, a tab chosen leaves the page too.
        _framed_lab(page, base)
        page.get_by_role("button", name="Split view").click()
        page.frame_locator(_BESIDE).locator("body").wait_for(timeout=WAIT_MS)
        page.get_by_role("button", name="Stop JupyterLab").click()
        page.get_by_role("button", name="Start JupyterLab").wait_for(
            timeout=WAIT_MS)
        assert _beside_path(page) is None
        # The layout's switch is Lab's alone: with Lab not framed, the line
        # holds none.
        assert page.locator("nav.app-tabs .app-tabs__control").count() == 0, (
            "the layout's switch is left on the line with Lab stopped")
        with page.expect_navigation():
            ribbon_tab("Molbuilder").click()
        assert page.url == f"{base}/molbuilder", page.url


def test_the_layout_never_reloads_lab(page, one_port):
    """Showing a tab beside Lab, dragging the boundary, choosing a tab, the
    page's own heartbeat, a status that cannot be read and giving Lab the
    whole width must never take Lab's frame out or load it again, or every
    notebook open in it is torn down mid-work (`web/jupyter.md` § 4.4, *The
    layout never reloads Lab*) -- nor may the heartbeat or a status that
    cannot be read load the tab on the left, whose page would lose what the
    person was doing in it.  A frame loaded again is a new document: a mark
    left in the old one is gone.

    MUTATIONS THIS MUST FAIL AGAINST: Lab's frame moved into a new wrapper
    when going beside; the beside layout built again on each state-4 entry
    (the 30 s heartbeat re-enters it); the tab beside Lab taken out of the
    page where Lab is only hidden."""
    _framed_lab(page, one_port["base"])
    lab = page.locator("#nb-frame").element_handle().content_frame()
    lab.evaluate("window.__keptAcross = true")

    def kept(frame):
        return page.evaluate(
            "(s) => !!document.querySelector(s).contentWindow.__keptAcross",
            frame)

    page.get_by_role("button", name="Split view").click()
    page.frame_locator(_BESIDE).locator("#molview-host").wait_for(
        timeout=WAIT_MS)
    edge = page.locator(".drag-edge:visible").bounding_box()
    x, y = edge["x"] + edge["width"] / 2, edge["y"] + edge["height"] / 2
    width_before = page.locator(_BESIDE).bounding_box()["width"]
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 120, y, steps=12)
    page.mouse.up()
    assert page.locator(_BESIDE).bounding_box()["width"] > width_before, (
        "the boundary did not move")
    page.locator("nav.app-tabs .app-tabs__ribbon:not([hidden]) a",
                 has_text="Structure optimization").click()
    _until(lambda: _beside_path(page) == "/structure-optimization",
           within_s=WAIT_MS / 1000, what="the tab chosen shown beside Lab")
    page.frame_locator(_BESIDE).locator("body").wait_for(timeout=WAIT_MS)
    page.evaluate("(s) => { document.querySelector(s).contentWindow"
                  ".__keptAcross = true; }", _BESIDE)
    # THE PAGE'S OWN HEARTBEAT: its next status answer, and the row it
    # redraws from it -- a switch drawn anew on the line in place of the one marked.
    page.evaluate("document.querySelector('nav.app-tabs .app-tabs__control')"
                  ".__drawnBefore = true")
    with page.expect_response(lambda r: "/api/jupyter/status" in r.url,
                              timeout=45_000):
        pass
    page.wait_for_function(
        "() => { const b = document.querySelector('nav.app-tabs .app-tabs__control');"
        " return b && !b.__drawnBefore; }", timeout=WAIT_MS)
    assert kept(_BESIDE), "the heartbeat loaded the tab beside Lab again"
    # A STATUS THAT CANNOT BE READ -- the connection gone for a moment -- and
    # the person's Try again: both frames out of sight and back, neither
    # loaded, the line naming the left frame's tab again.
    page.route("**/api/jupyter/status*", lambda route: route.abort(), times=1)
    page.get_by_role("button", name="Try again").click(timeout=45_000)
    page.get_by_role("button", name="Full view").wait_for(
        timeout=WAIT_MS)
    assert kept(_BESIDE), (
        "a status that could not be read loaded the tab beside Lab again")
    assert ["Structure optimization", "true"] in _line(page)["current"]
    page.get_by_role("button", name="Full view").click()
    assert _beside_path(page) is None
    assert not lab.is_detached(), "Lab's frame was taken out of the page"
    assert kept("#nb-frame"), "Lab was loaded again"


def test_a_tab_beside_lab_that_could_not_load_leaves_lab_shown(
        page, one_port):
    """A tab chosen beside Lab that the browser could not load -- the
    connection gone for a moment as it was chosen -- shows the browser's own
    error page, another origin's.  The page's heartbeat must go on showing
    Lab and the tab beside it, never stop on a page it may not read, or Lab
    is hidden behind a *Try again* that never brings it back
    (`web/jupyter.md` § 4.4, *The layout never reloads Lab*; § 4.0, a
    status not read is never the end).

    MUTATION THIS MUST FAIL AGAINST: the left frame's address read outside
    the guard another origin's page sets off."""
    _framed_lab(page, one_port["base"])
    page.get_by_role("button", name="Split view").click()
    page.frame_locator(_BESIDE).locator("#molview-host").wait_for(
        timeout=WAIT_MS)
    page.route("**/structure-optimization*", lambda route: route.abort(),
               times=1)
    page.locator("nav.app-tabs .app-tabs__ribbon:not([hidden]) a",
                 has_text="Structure optimization").click()
    # THE PAGE'S OWN HEARTBEAT, and the row it redraws from it.
    page.evaluate("document.querySelector('nav.app-tabs .app-tabs__control')"
                  ".__drawnBefore = true")
    with page.expect_response(lambda r: "/api/jupyter/status" in r.url,
                              timeout=45_000):
        pass
    page.wait_for_function(
        "() => { const b = document.querySelector('nav.app-tabs .app-tabs__control');"
        " return b && !b.__drawnBefore; }", timeout=WAIT_MS)
    assert page.get_by_role("button",
                            name="Full view").is_visible(), (
        "a tab beside Lab that could not load hid Lab")
    assert page.locator("#nb-frame").is_visible()


def test_a_boundary_dragged_across_lab_ends_where_it_is_let_go(
        page, one_port):
    """A boundary dragged across Lab's frame must end where the person lets
    go, or the frame under the pointer swallows the drag and the boundary
    stalls or sticks to the pointer (`web/runtime.md` § 3, *An edge dragged
    to resize*; `web/jupyter.md` § 4.4).  Measured 2026-12-29 in Chromium: a
    frame takes every move made over it, the release with them, unless the
    page's frames pass the pointer to the page while it drags.

    MUTATION THIS MUST FAIL AGAINST: the frames not passing the pointer to
    the page while an edge drags (`.drag-edge`, `lib/page-shell.css`)."""
    _framed_lab(page, one_port["base"])
    page.get_by_role("button", name="Split view").click()
    page.frame_locator(_BESIDE).locator("body").wait_for(timeout=WAIT_MS)
    boundary = page.locator(".drag-edge:visible")
    box = boundary.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    let_go = x + 100                     # over Lab, inside the least widths
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(let_go, y, steps=10)
    page.mouse.up()
    page.mouse.move(let_go + 150, y, steps=5)        # no button held
    box = boundary.bounding_box()
    assert abs(box["x"] + box["width"] / 2 - let_go) <= 2, (
        f"the boundary ended at {box['x'] + box['width'] / 2}, "
        f"let go at {let_go}")
