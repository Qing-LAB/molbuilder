"""A setting's help names its sources, each with a link to follow
(`engines/template.md`, the `refs` row): a paper by its DOI, a web page by
its address.  Drawn by ``form-schema.js``'s help from citations as the
bibliography's reader resolves them (`references.citation_for`): the cutoff's
web page, and a paper with a DOI beside it.

THE FAILURE IT CATCHES: a web page shown as a bare title -- the help linked
DOIs alone, so the SIESTA developers' optical tutorial, cited by the optical
spectrum cutoff, gave the reader nothing to follow (2.99.4's review).
"""
from __future__ import annotations

import textwrap
import threading
from pathlib import Path

import pytest

from molbuilder import template as T
from molbuilder.references import citation_for

STATIC = Path(__file__).resolve().parents[1] / "molbuilder" / "web" / "static"


@pytest.fixture
def lib_server():
    from flask import Flask, send_from_directory
    from werkzeug.serving import make_server

    app = Flask(__name__)

    @app.route("/lib/<path:p>")
    def lib(p):
        return send_from_directory(STATIC / "lib", p)

    @app.route("/")
    def root():
        return textwrap.dedent("""
            <!doctype html><html><body>
              <div id="container"></div>
              <script src="/lib/dom.js"></script>
              <script src="/lib/form-schema.js"></script>
            </body></html>
        """)

    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_a_paper_links_its_doi_and_a_web_page_its_address(page, lib_server):
    paper, web_page = citation_for("Sun2020"), citation_for("SiestaOptical2021")
    # The cutoff's own help, long enough to be drawn as the expandable box
    # its sources are listed in.
    cutoff = next(i for i in T.read_catalogue(T.load_catalogue()).items
                  if i.name == "optical_energy_max")
    schema = {"sections": [{"id": "main", "title": "Main", "fields": [{
        "name": "optical_energy_max", "id": "f-cut", "kind": "number",
        "label": "Optical spectrum cutoff", "unit": cutoff.unit,
        "default": cutoff.default,
        "help": cutoff.help,
        "refs": [paper, web_page]}]}]}
    page.goto(lib_server, wait_until="domcontentloaded")
    page.wait_for_function(
        "() => window.molbuilder && window.molbuilder.formSchema"
        "      && window.molbuilder.dom", timeout=5000)
    page.evaluate("(s) => window.molbuilder.formSchema.renderForm("
                  "  document.getElementById('container'), s)", schema)
    rows = page.evaluate("""() => [...document.querySelectorAll(
        '.schema-help-refs li')].map(li => ({
            text: li.textContent,
            links: [...li.querySelectorAll('a')].map(a => a.getAttribute('href'))}))""")
    assert [r["links"] for r in rows] == [
        ["https://doi.org/" + paper["doi"]],
        ["https://docs.siesta-project.org/projects/siesta/en/school-2021/"
         "tutorials/optical-properties"]], rows
    assert rows[1]["text"].startswith("Calculation of optical properties"), rows
    assert "docs.siesta-project.org" in rows[1]["text"], rows
