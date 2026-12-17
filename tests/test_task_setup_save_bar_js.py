"""The save bar says what is unsaved — `task-setup.md` § 7a, § 9a.1.

Every card of the page folds, the editor of `task.json` and
`job-request.json` among them, and Save sits in a bar pinned to the bottom of
the window. ONE rule is load-bearing:

    a buffer that differs from its file on disk is said, in the bar --
    either record's.

Getting that wrong is silent and expensive — you set up a calculation through
the cards, never press Save, and close the tab with nothing written. It was
wrong once already: "dirty" was measured against the last text *put into* the
editor, which the cards rewrite on every edit, so a card edit was never
unsaved.

These run the page as the app serves it: `/task-setup`'s markup on jsdom, its
classic scripts, then the sidebar's module and the page's own
(`task-setup/viewer.js`), on a calculation `molbuilder describe` wrote
(`support.road.described`), every request answered by the app serving the
tree (`support.node_esm.served`) -- the page under node
(`support.task_setup_page.under_node`).  A person's moves are the page's
own: a card's field changed and left, Save pressed, the editor typed in.
"""
from __future__ import annotations

import json

import pytest

from support.task_setup_page import under_node

#: What a person does and reads on the page.
_PERSON = r"""
const $ = (id) => document.getElementById(id);
const pageBusy = window.molbuilder.pageBusy;
// WHAT THE BAR SAYS: its words shown, and the bar marked so -- and the
// folder the page shows, by its name.
const bar = () => ({ words: !$("ts-dirty").hidden,
                     bar: $("ts-savebar").getAttribute("data-dirty"),
                     shown: $("ts-path").querySelector(".ts-path-here")
                            .textContent });
// THE FIRST STAGE RENAMED in the stage table: typed, the field left.
function renamed() {
  const name = $("ts-stage-table").querySelector("tbody input.ts-cell-name");
  name.value += "x";
  name.dispatchEvent(new Event("change", { bubbles: true }));
}
// THREADS PER RANK set to ``n`` on the run card that states it -- the
// calculation's own -- and its write ended, the fence released.
async function threads(n) {
  const field = document.querySelector(
    '.ts-row[data-setting="omp_threads"][data-kind="chosen"] .ts-runval');
  field.value = String(n);
  field.dispatchEvent(new Event("change", { bubbles: true }));
  while (pageBusy.isClaimed()) await turn();
}
// A HAND EDIT IN THE EDITOR: the description's first stage renamed, typed
// into its tab (`+input`, CodeMirror's word for typing).
function typed() {
  const cm = document.querySelector("#ts-editor .CodeMirror").CodeMirror;
  const task = JSON.parse(cm.getValue());
  task.stages[0].name += "x";
  cm.replaceRange(JSON.stringify(task, null, 2) + "\n", cm.posFromIndex(0),
                  cm.posFromIndex(cm.getValue().length), "+input");
}
// HOW MANY TIMES THE STAGE TABLE IS DRAWN from now on: each draw writes its
// head row once.
function counting() {
  const head = $("ts-stage-table").querySelector("thead");
  const seen = [];
  const watch = new MutationObserver((rs) => seen.push(...rs));
  watch.observe(head, { childList: true });
  return () => [...seen, ...watch.takeRecords()]
    .filter((r) => r.addedNodes.length).length;
}
"""


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """The road's tree (`support.road.road_tree`), the app answering from it."""
    from support.road import road_tree
    return road_tree(tmp_path, monkeypatch)


@pytest.fixture
def calc(tree):
    """A calculation as `molbuilder describe` wrote it, its job request
    stating one thread per rank -- the value the run card changes to two."""
    from support.road import described, read_request
    calc = described(tree)
    request = read_request(calc)
    assert request["execution"]["omp_threads"] == 1, request["execution"]
    return calc


@pytest.fixture
def no_description(tree):
    """A folder of the tree holding nothing: no description, no hand-over."""
    folder = tree / "P" / "empty"
    folder.mkdir(parents=True)
    return folder


def _on_the_page(app_at, folder, moves: str) -> dict:
    """``moves``, what a person does and reads (:data:`_PERSON`), run on
    Task setup under node, opened on ``folder``
    (`support.task_setup_page.under_node`)."""
    return under_node(app_at, folder, _PERSON + moves)


#: (what happened, the folder -- its fixture --, the person's moves, is it
#: unsaved)
_ROWS = [
    ("what the folder holds is not an unsaved edit", "calc", "", False),
    ("a card edit of the description is unsaved", "calc",
     "renamed(); await settled();", True),
    ("a card edit of the job request alone is unsaved", "calc",
     "await threads(2); await settled();", True),
    ("saving settles it -- the folder re-read carries the edit", "calc",
     "await threads(2); await settled();"
     " $('ts-save').click(); await settled();", False),
    ("a folder with no description starts clean", "no_description", "",
     False),
]


@pytest.mark.parametrize("what,folder,moves,unsaved", _ROWS,
                         ids=[r[0] for r in _ROWS])
def test_the_bar_says_what_is_not_on_disk(app_at, request, what, folder,
                                          moves, unsaved):
    """Whether the bar says *edited — not saved*: its words shown, and the
    bar marked so (the mark is what hides the "nothing unsaved" line)."""
    where = request.getfixturevalue(folder)
    out = _on_the_page(app_at, where,
                       moves + "\nconsole.log(JSON.stringify(bar()));")
    assert out["shown"] == where.name, f"the page is not on {where}: {out}"
    assert out["bar"] == ("true" if out["words"] else "false"), (
        "the bar's mark and its words disagree: " + json.dumps(out))
    assert out["words"] is unsaved, what


#: (what changed the buffers, the moves, how many times the read-back draws
#: the stage table once the last move's write has ended)
_READ_BACK = [
    ("a hand edit in the editor is read back into the stage table",
     "typed();", 1),
    ("the page's own write is not drawn again after its fence",
     "await threads(2);", 0),
    ("a card's write inside a hand edit's pause leaves it read back",
     "typed(); await threads(2);", 1),
]


@pytest.mark.parametrize("what,moves,drawn", _READ_BACK,
                         ids=[r[0] for r in _READ_BACK])
def test_the_stage_table_is_drawn_again_from_a_hand_edit_only(
        app_at, calc, what, moves, drawn):
    """§ 7a: a card's write draws the cards once, under the fence; § 9a: a
    hand edit in the editor is read back into them, a card's write inside
    its pause too.  Through 2.68.2 the read-back drew the stage table again
    after the page's own write, after the fence's release, and a value typed
    in a stage cell and Tab left the person on the page's body.

    MUTATIONS THIS MUST FAIL AGAINST: the read-back drawing the stage table
    at every change of a buffer; the read-back judging by the last change
    of its pause alone."""
    out = _on_the_page(app_at, calc, moves + """
        const drawn = counting();
        await settled();
        console.log(JSON.stringify({ drawn: drawn() }));
    """)
    assert out == {"drawn": drawn}, what
