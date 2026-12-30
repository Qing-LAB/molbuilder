"""Every example notebook molbuilder ships, run as a person runs it --
`engines/vibration-frames.md` § 6.1 -- on `molbuilder-jupyternb`'s own
Python.

The silent failures: an example that no longer runs on the code it shows --
a call renamed, a closed form of the science the toolkit stopped meeting, a
figure no longer drawn, a cell that errors -- shipped to every
installation's `notebooks/examples/`; and a notebook writing into the
person's projects tree.  Each notebook's own asserts are the checks (the
vibration module's, each against the science or a measured number, § 6.1);
this runs each whole,
as a person meets it -- written into a projects tree of the test's own by
the door installation asks (`projects.write_examples`), run from its folder
there, its saved outputs cleared -- twice in one kernel as *Run All* twice
does, its kernel's environment the Jupyter tab's door's
(`jupyter.notebook_environment`) on a base cleared of molbuilder's
settings, that tree its projects root; transport's with no run of the
person's named, its last cells skipped (`engines/transport-physics.md` § 2.11, *The
notebook*).  Saved outputs are not compared (§ 6.1: they
hold the numpy of the run that saved them).  And each notebook's marimo form
(`execution/job-contracts.md` § 2.5): marimo's converter's making of the
notebook, every code cell of it as written, every link between its parts
reaching an anchor, run to its end in marimo's kernel, as its editor runs
it.

Run where the opt-in `molbuilder-jupyternb` env is installed; skipped
elsewhere.
"""
from __future__ import annotations

import ast
import itertools
import json
import os
import subprocess

import pytest

from molbuilder import data_dir
from support.tooling import needs

pytestmark = needs("molbuilder-jupyternb")

#: THE RUNNER, on the notebook env's own Python (`nbclient`, `nbformat`, its
#: recipe's): the notebook read, its saved outputs cleared, its cells twice in
#: one kernel -- *Run All*, then *Run All* again, each cell a copy of its own
#: -- and the notebook so run written for the test to read.
_RUNNER = """
import copy, sys
import nbformat
from nbclient import NotebookClient
nb = nbformat.read(sys.argv[1], as_version=4)
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.outputs, cell.execution_count = [], None
again = copy.deepcopy(nb.cells)
for cell in again:
    cell["id"] = cell["id"][:58] + "-again"
nb.cells = nb.cells + again
NotebookClient(nb, kernel_name="python3", timeout=900, record_timing=False,
               resources={"metadata": {"path": sys.argv[3]}}).execute()
nbformat.write(nb, sys.argv[2])
"""

#: EVERY EXAMPLE NOTEBOOK MOLBUILDER SHIPS, by name.
_SHIPPED = sorted(p.name for p in (data_dir() / "examples").glob("*.ipynb"))


@pytest.mark.parametrize("name", _SHIPPED)
def test_every_shipped_notebook_runs_whole_twice_in_one_kernel(name,
                                                              tmp_path):
    """§ 6.1: each notebook molbuilder ships, written into a projects tree as
    installation writes it and run from its folder there, runs to its end
    twice in one kernel -- every code cell run, none with an error, every
    assert of its own holding (the first failing one named by its cell),
    every cell that draws (tagged ``plot``) drawing its figure both times --
    and the tree it was given holds afterwards exactly the examples written,
    as written: nothing saved into it."""
    from support.real_engine import env_bin
    from molbuilder.jupyter import notebook_environment
    from molbuilder.projects import write_examples
    assert _SHIPPED, "molbuilder ships no example notebook"
    sentinel = tmp_path / "sentinel"
    written = {d.path: d.path.read_bytes()
               for d in write_examples(base=sentinel)}
    notebook = next(p for p in written if p.name == name)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    base = {k: v for k, v in os.environ.items()
            if not k.startswith("MOLBUILDER_")}
    base.update(MOLBUILDER_PROJECTS=str(sentinel / "projects"),
                MOLBUILDER_CONFIG_DIR=str(tmp_path / "cfg"),
                TMPDIR=str(tmp), MPLCONFIGDIR=str(tmp_path / "mpl"),
                IPYTHONDIR=str(tmp_path / "ipython"),
                JUPYTER_RUNTIME_DIR=str(tmp_path / "jupyter-runtime"),
                JUPYTER_DATA_DIR=str(tmp_path / "jupyter-data"))
    ran = tmp_path / "ran.ipynb"
    done = subprocess.run(
        [str(env_bin("molbuilder-jupyternb") / "python"), "-c", _RUNNER,
         str(notebook), str(ran), str(notebook.parent)],
        env=notebook_environment("", base=base), capture_output=True,
        text=True, timeout=1800)
    assert done.returncode == 0, (done.stdout + done.stderr)[-6000:]
    cells = json.loads(ran.read_text())["cells"]
    half = len(cells) // 2
    code = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    assert [i for i in code if not cells[i].get("execution_count")] == []
    assert [i for i in code for o in cells[i].get("outputs", [])
            if o["output_type"] == "error"] == []
    plots = [i for i, c in enumerate(cells[:half])
             if "plot" in c.get("metadata", {}).get("tags", [])]
    assert plots, f"no cell of {name} is tagged to draw"
    for i in plots + [half + i for i in plots]:
        drew = [o for o in cells[i].get("outputs", [])
                if "image/png" in o.get("data", {})]
        assert drew, (f"cell {i % half} drew no figure "
                      f"({'second' if i >= half else 'first'} run)")
    files = {p: p.read_bytes() for p in sentinel.rglob("*") if p.is_file()}
    assert files == written, sorted(str(p) for p in set(files) ^ set(written))


#: THE MARIMO FORM MADE NOW, on the notebook env's own Python, where marimo is
#: installed: the notebook's JSON in, the form out (`example_forms`).
_FORM = """
import sys
from molbuilder.example_forms import marimo_form
sys.stdout.write(marimo_form(open(sys.argv[1], encoding="utf-8").read()))
"""


#: THE MARIMO FORM READ BACK by marimo's own reader, on the notebook env's own
#: Python: each of its cells' code, in order.
_CELLS = """
import json, sys
from marimo._convert.converters import MarimoConvert
form = open(sys.argv[1], encoding="utf-8").read()
json.dump([c.code for c in MarimoConvert.from_py(form).to_ir().cells],
          sys.stdout)
"""


def _unversioned(form):
    """A marimo form without the converter's version line, which names the
    marimo that made it and nothing of the notebook."""
    import re
    return re.sub(r'__generated_with = "[^"]*"', "", form)


def _as_written(cell):
    """A notebook's code cell as its marimo form holds it, copied as
    written: its source, below the line marimo writes for the cell's
    tags."""
    tags = cell.get("metadata", {}).get("tags", [])
    line = f"# Cell tags: {', '.join(sorted(tags))}\n" if tags else ""
    return line + "".join(cell["source"]).strip()


def _first_change(form_name, cell_id, written, held):
    """Where a marimo form first departs from a code cell as written: the
    cell, and its first line that differs, as written and as held."""
    line = next(((a, b) for a, b in itertools.zip_longest(
        written.splitlines(), held.splitlines()) if a != b), (written, held))
    return (f"{form_name} holds code cell {cell_id} rewritten by the "
            f"converter -- a comment dropped or moved, or a name renamed; its "
            f"first change: {line[0]!r} -> {line[1]!r}")


def _outside_functions(tree):
    """Every node of a cell at its own level: its top, and its loops',
    `with`s', comprehensions' and branches' insides -- no function's or
    class's body, each of those given as the node that defines it."""
    todo = list(ast.iter_child_nodes(tree))
    while todo:
        node = todo.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.Lambda, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(node))


def _closures_on_cell_names(tree):
    """Each ``(function, name)`` where a function a later cell can call --
    a ``def``, ``class`` or ``lambda`` bound at the cell's level under a name
    without `_` -- reads a `_` name the cell binds at its level (at its top,
    or as a loop's, a `with`'s or a comprehension's target there)."""
    level = list(_outside_functions(tree))
    bound = {n.id for n in level
             if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
    bound |= {n.name for n in level if isinstance(
        n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    bound |= {(a.asname or a.name).split(".")[0] for n in level
              if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    called = [(n.name, n) for n in level if isinstance(
        n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    called += [(t.id, n.value) for n in level if isinstance(n, ast.Assign)
               and isinstance(n.value, ast.Lambda) for t in n.targets
               if isinstance(t, ast.Name)]
    found = []
    for function, node in called:
        if function.startswith("_"):
            continue
        inside = list(ast.walk(node))[1:]
        own = {n.arg for n in inside if isinstance(n, ast.arg)}
        own |= {n.id for n in inside
                if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
        own |= {n.name for n in inside if isinstance(
            n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        read = {n.id for n in inside
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        found += [(function, name) for name in sorted(read - own)
                  if name.startswith("_") and name in bound]
    return found


@pytest.mark.parametrize("name", _SHIPPED)
def test_every_marimo_form_is_its_notebook_converted_and_runs_to_its_end(
        name, tmp_path):
    """`execution/job-contracts.md` § 2.5: each notebook's marimo form, as
    shipped, is marimo's converter's making of the shipped notebook, every
    code cell of the notebook in it as written, every link from one part to
    another reaching an anchor of the form, no function a later cell calls
    reading a `_` name of its own cell; written into a projects tree as
    installation writes it and run from its folder there in marimo's kernel,
    as its editor runs it, it runs to its end -- every assert of its own
    holding, no cell raising -- and the tree holds afterwards exactly the
    examples written.

    THE SILENT FAILURES: a marimo form left behind its notebook -- the
    notebook changed, the form not made again; a code cell the converter
    rewrote -- a comment dropped or moved, a name renamed (`name_1`, `_name`)
    -- which a notebook written to marimo's rule never meets; a link that
    goes nowhere in marimo, which knows no Jupyter cell; a function a later
    cell calls reading a `_` name its cell bound, which marimo's kernel drops
    once the cell has run -- a script keeps it, so the form ran as one and
    failed in marimo's editor; and a form that no longer runs.
    """
    import re
    from support.real_engine import env_bin
    from molbuilder.example_forms import marimo_form_name
    from molbuilder.jupyter import notebook_environment
    from molbuilder.projects import write_examples
    python = str(env_bin("molbuilder-jupyternb") / "python")
    shipped = data_dir() / "examples" / name
    form_name = marimo_form_name(name)
    shipped_form = shipped.with_name(form_name)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    base = {k: v for k, v in os.environ.items()
            if not k.startswith("MOLBUILDER_")}
    base.update(MOLBUILDER_PROJECTS=str(tmp_path / "sentinel" / "projects"),
                MOLBUILDER_CONFIG_DIR=str(tmp_path / "cfg"),
                TMPDIR=str(tmp), MPLCONFIGDIR=str(tmp_path / "mpl"),
                MPLBACKEND="Agg",
                XDG_CONFIG_HOME=str(tmp_path / "xdg-config"),
                XDG_CACHE_HOME=str(tmp_path / "xdg-cache"))
    env = notebook_environment("", base=base)
    made = subprocess.run([python, "-c", _FORM, str(shipped)], env=env,
                          capture_output=True, text=True, timeout=600)
    assert made.returncode == 0, made.stderr[-4000:]
    form = shipped_form.read_text(encoding="utf-8")
    assert _unversioned(form) == _unversioned(made.stdout), (
        f"{form_name} is not what the converter makes of {name}: "
        '"${CONDA_PREFIX:?}/bin/python" tools/make_example_runs.py SCRATCH '
        "--only forms makes it again")
    # EVERY CODE CELL AS WRITTEN: the form, read back by marimo's own reader,
    # opens with the import the converter adds for the prose cells, then one
    # cell for each cell of the notebook, in order.
    read = subprocess.run([python, "-c", _CELLS, str(shipped_form)], env=env,
                          capture_output=True, text=True, timeout=600)
    assert read.returncode == 0, read.stderr[-4000:]
    back = json.loads(read.stdout)
    cells = [c for c in json.loads(shipped.read_text(encoding="utf-8"))
             ["cells"] if "".join(c["source"]).strip()]
    assert (back[:1] == ["import marimo as mo"]
            and len(back) == len(cells) + 1), (
        f"{form_name}: {len(back)} cells for the {len(cells)} of {name}")
    rewritten = [(c.get("id"), _as_written(c), code)
                 for c, code in zip(cells, back[1:])
                 if c["cell_type"] == "code" and code != _as_written(c)]
    assert rewritten == [], _first_change(form_name, *rewritten[0])
    # A CELL'S `_` NAMES STAY IN ITS RUN: no function a later cell calls
    # reads one.
    closures = [(c.get("id"), function, used) for c in cells
                if c["cell_type"] == "code" for function, used
                in _closures_on_cell_names(ast.parse("".join(c["source"])))]
    assert closures == [], (
        "{}: code cell {}'s {} reads {}, a `_` name of its cell, which "
        "marimo's kernel drops once the cell has run -- a function a later "
        "cell calls reads only names without `_` "
        "(`execution/job-contracts.md` § 2.5); all: {}".format(
            name, *closures[0], closures) if closures else "")
    # Any in-page target, so a link left in Jupyter's form
    # (`#cell-id=<id>`) counts as one reaching no anchor.
    links = set(re.findall(r"\]\(#([^)\s]+)\)", form))
    anchors = set(re.findall(r'id="([^"]+)"', form))
    assert sorted(links - anchors) == [], "links reaching no anchor"

    written = {d.path: d.path.read_bytes()
               for d in write_examples(base=tmp_path / "sentinel")}
    ran = next(p for p in written if p.name == form_name)
    # IN MARIMO'S KERNEL, as its editor runs it -- which drops a cell's `_`
    # names once the cell has run, where a script keeps them: its outputs to
    # tmp_path, marimo's own folder (`__marimo__`) under the cache prefix.
    kernel = dict(env, HOME=str(tmp_path / "home"),
                  XDG_DATA_HOME=str(tmp_path / "xdg-data"),
                  XDG_STATE_HOME=str(tmp_path / "xdg-state"),
                  PYTHONPYCACHEPREFIX=str(tmp_path / "pycache"))
    outputs = tmp_path / "ran.ipynb"
    done = subprocess.run([python, "-m", "marimo", "export", "ipynb", str(ran),
                           "-o", str(outputs), "--include-outputs", "-f"],
                          cwd=ran.parent, env=kernel, capture_output=True,
                          text=True, timeout=1800)
    said = (done.stdout + done.stderr)[-6000:]
    assert outputs.is_file(), said
    run = json.loads(outputs.read_text(encoding="utf-8"))["cells"]
    named = ["the converter's `import marimo as mo`"] + [c.get("id")
                                                        for c in cells]
    assert len(run) == len(named), (len(run), len(named), said)
    raised = [(cell, out.get("ename"), out.get("evalue"))
              for cell, ran_cell in zip(named, run)
              for out in ran_cell.get("outputs", [])
              if out.get("output_type") == "error"]
    assert raised == [], (
        "{}, in marimo's kernel: cell {} raised {}: {}".format(
            form_name, *raised[0]) if raised else "")
    assert done.returncode == 0, said
    files = {p: p.read_bytes() for p in (tmp_path / "sentinel").rglob("*")
             if p.is_file()}
    assert files == written, sorted(str(p) for p in set(files) ^ set(written))


#: THE TRANSPORT EXAMPLE'S MODEL CELLS, run with one number of its setup cell
#: changed as a person changes it -- the new value set after the cell's own --
#: every code cell up to its Part III, on the notebook env's own Python; a
#: cell that stops at a check says which, and the check's line.
_CHANGED = """
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: None
cells = json.load(open(sys.argv[1]))["cells"]
end = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown"
           and "".join(c["source"]).startswith("## Part III"))
names = {}
for i, c in enumerate(cells[:end]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if "eps_lead, t_lead =" in src:
        src += "\\n" + sys.argv[2] + "\\n"
    try:
        exec(compile(src, f"cell {i}", "exec"), names)
    except AssertionError:
        import traceback
        traceback.print_exc()
        line = traceback.extract_tb(sys.exc_info()[2])[-1].lineno
        sys.exit(f"cell {i} stopped at its check: "
                 f"{src.splitlines()[line - 1].strip()}")
"""

#: NUMBERS A PERSON CHANGES in the setup cell, each within the conditions the
#: example's table *When the benchmarks apply* states: the contact as weak as
#: the bond its resonance holds a molecule by; the bonding orbital 1.5 eV in
#: from either edge of the lead's band; the antibonding one eleven widths
#: away, `t_mol` -0.5; both broadenings a thirtieth of their own, twenty
#: times them, and 0.1 eV, which smears the resonances; the lead's alone
#: doubled, which skips the benchmarks that need the two equal and says so;
#: a narrower
#: lead; no charging; 1000 K -- each running to its end.  Then a charging its
#: cycle does not settle at the shipped mix, `U` 6 eV, stopping in the words
#: that say so and how to settle it; and the table's own examples where a
#: benchmark fails, each stopping at the check it names: the antibonding
#: level near enough to affect the resonance's fit (`t_mol` -0.3), the
#: bonding level 0.5 eV from either edge -- each at the Breit-Wigner
#: benchmark -- the broadenings at 0.15 eV at its peak's position, and a
#: broadening so small that roundoff parts the lead's doubling from its
#: closed form.
#: Each row: whether the cells run to their end, and the words their output
#: must hold.
_CHANGES = {"t_c = -0.3": (True, ()), "eps_mol = -1.0": (True, ()),
            "eps_mol = 4.0": (True, ()), "t_mol = -0.5": (True, ()),
            "eta_lead = eta_device = 3e-5": (True, ()),
            "eta_lead = eta_device = 2e-2": (True, ()),
            "eta_lead = eta_device = 0.1": (True, ()),
            "eta_lead = 2e-3": (True, ("Matched-broadening chain and "
                                       "resonance benchmarks skipped.",)),
            "t_lead = -1.0": (True, ()), "U = 0.0": (True, ()),
            "kT = 0.086173": (True, ()),
            "U = 6.0": (False, ("SCF did not converge at 0.4 V",
                                "Try a smaller mixing weight")),
            "t_mol = -0.3": (False, ("stopped at its check", "gamma_mo")),
            "eps_mol = -2.0": (False, ("stopped at its check", "gamma_mo")),
            "eps_mol = 5.0": (False, ("stopped at its check", "gamma_mo")),
            "eta_lead = eta_device = 0.15": (False, ("stopped at its check",
                                                     "abs(_peak - _level)")),
            "eta_lead = eta_device = 1e-6": (False, ("stopped at its check",
                                                     "gap < 1e-6"))}


@pytest.mark.parametrize("change", list(_CHANGES))
def test_the_transport_examples_checks_hold_for_a_number_a_person_changes(
        change, tmp_path):
    """`engines/transport-physics.md` § 2.11, *The notebook*: change a number in its
    setup cell and run it again -- its checks are written with the model's
    own numbers, their tolerances scaling with them, under the conditions its
    table *When the benchmarks apply* states.  Each change within them: every
    cell up to Part III runs to its end, every assert holding; a
    self-consistent cycle that does not settle stops saying so, and how to
    settle it; each of the table's examples where a benchmark fails stops at
    that benchmark's check.  THE SILENT FAILURES: a check that stops on a
    number the notebook's own text invites -- the contact `t_c` as weak as
    its resonance's bond -- blaming the bias window for a margin of its own;
    a cycle that does not settle handing on no density, the next cell dying
    of a `TypeError`; the table saying a change breaks a benchmark it no
    longer breaks."""
    from support.real_engine import env_bin
    notebook = data_dir() / "examples" / "transport-junction-by-hand.ipynb"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MOLBUILDER_")}
    env.update(MPLCONFIGDIR=str(tmp_path / "mpl"), TMPDIR=str(tmp_path))
    done = subprocess.run(
        [str(env_bin("molbuilder-jupyternb") / "python"), "-c", _CHANGED,
         str(notebook), change],
        env=env, capture_output=True, text=True, timeout=600, cwd=tmp_path)
    said = done.stdout + done.stderr
    ends, words = _CHANGES[change]
    assert (done.returncode == 0) is ends, said[-3000:]
    for w in words:
        assert w in said, (w, said[-3000:])
