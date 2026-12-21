"""The one list of choices -- ``lib/one-stop-list.js`` (ui-contract.md § 4.1).

The sidebar's rows, the spectrum's modes and the run history's states are
mounted by it, so its keys are every list's keys.  Each row of the table is a
behaviour, named for its failure:

* ONE TAB STOP -- the chosen item, else the first: a list of a hundred modes
  that costs a hundred presses to cross is no keyboard path;
* the ARROWS and Home / End move it, passing over an item put out of view
  of its own (a filter's ``display: none``) -- the stop moved onto it leaves
  the keys nowhere -- while a list inside a shut panel keeps its stop;
* a control inside an item is a stop only while its item holds the list's;
* a list redrawn under the keys keeps them on the item carrying its id,
  and on a control inside it carrying its id, its text's cursor where it
  was (a weight being typed in a modes row);
* Enter does what a click on the item does -- the page's own click handler,
  so the mouse and the keys reach one action -- and, where choosing twice
  commits, Enter on the chosen item commits;
* a key pressed on a control inside an item is that control's -- a row's own
  menu button keeps its Enter.

The module runs on a page's DOM (`support.node_esm.run_node`, ``dom``): the
list as markup, the keys, clicks and focus the browser's own.
"""
from __future__ import annotations

import json

import pytest

from support.node_esm import LIB, run_node

MODULE = LIB / "one-stop-list.js"

#: A LIST AS A PAGE WRITES IT: three items, the middle one chosen and
#: holding a control (a row's menu button), the last a box to type in
#: carrying an id of its own (a modes row's weight cell), each item
#: carrying its id.
_ITEMS = ('<li class="item" id="a">a</li>',
          '<li class="item on" id="b">b <button class="menu">b\'s menu</button></li>',
          '<li class="item" id="c">c <input id="c-weight" value="12.5"></li>')

#: The page's script: the list mounted, the page's own click handler on it,
#: and what a test reads back -- each item's stop, the item focus is on.
_PAGE = f"""
const list = document.getElementById("list");
const items = () => [...list.querySelectorAll(".item")];
const item = (id) => document.getElementById(id);
const menu = list.querySelector(".menu");
const clicks = [], commits = [];
list.addEventListener("click", (e) => clicks.push(e.target.closest(".item").id));
const mount = (o) => window.molbuilder.oneStopList.mount(list, o);
// THE LIST DRAWN AGAIN, its first ``n`` items new elements.
const drawn = (n) => {{ list.innerHTML = {json.dumps(_ITEMS)}.slice(0, n).join(""); }};
const key = (target, k) => target.dispatchEvent(new KeyboardEvent("keydown",
    {{ key: k, bubbles: true, cancelable: true }}));
const stops = () => items().map((i) => i.tabIndex);
const focused = () => items().includes(document.activeElement)
    ? document.activeElement.id : null;
const out = {{}};
"""

#: (what, the steps after the page above, what they leave)
_ROWS = [
    ("mounted, the stop is on the chosen item",
     "mount({ items: '.item', current: '.item.on' });",
     {"stops": [-1, 0, -1]}),
    ("nothing chosen, the stop is on the first",
     "item('b').classList.remove('on');"
     " mount({ items: '.item', current: '.item.on' });",
     {"stops": [0, -1, -1]}),
    ("ArrowDown moves the stop and the focus",
     "mount({ items: '.item', current: '.item.on' });"
     " key(item('b'), 'ArrowDown');",
     {"stops": [-1, -1, 0], "focused": "c"}),
    ("Home and End reach the ends",
     "mount({ items: '.item', current: '.item.on' });"
     " key(item('b'), 'Home'); key(item('a'), 'End');",
     {"stops": [-1, -1, 0], "focused": "c"}),
    ("a row a filter puts out of view is passed over, and holds no stop",
     "item('b').style.display = 'none';"
     " mount({ items: '.item', current: '.item.on' });"
     " key(item('a'), 'ArrowDown');",
     {"focused": "c", "stops": [-1, -1, 0]}),
    ("focus on a control inside an item moves the stop to that item",
     "mount({ items: '.item', current: '.item.on' });"
     " key(item('b'), 'ArrowDown'); menu.focus();",
     {"stops": [-1, 0, -1]}),
    ("a control inside an item is a stop only while the item holds it",
     "mount({ items: '.item', current: '.item.on' });"
     " const held = menu.tabIndex; key(item('b'), 'ArrowDown');"
     " out.menu = [held, menu.tabIndex];",
     {"menu": [0, -1]}),
    ("redrawn under the keys, they stay on the item carrying its id",
     "const api = mount({ items: '.item', current: '.item.on' });"
     " item('c').focus();"
     " api.redraw(() => drawn(3));"
     " out.again = document.activeElement === item('c');",
     {"again": True, "stops": [-1, -1, 0]}),
    ("redrawn under the keys in a control inside an item, they stay on the"
     " control carrying its id, its cursor where it was",
     "const api = mount({ items: '.item', current: '.item.on' });"
     " const cell = document.getElementById('c-weight');"
     " cell.focus(); cell.setSelectionRange(1, 3);"
     " api.redraw(() => drawn(3));"
     " const again = document.getElementById('c-weight');"
     " out.kept = [document.activeElement === again && again !== cell,"
     "             again.selectionStart, again.selectionEnd];",
     {"kept": [True, 1, 3]}),
    ("redrawn under the keys, their item gone, they go to the stop",
     "const api = mount({ items: '.item', current: '.item.on' });"
     " item('c').focus();"
     " api.redraw(() => drawn(2));"
     " out.again = document.activeElement === item('b');",
     {"again": True}),
    ("redrawn with the keys elsewhere, focus is left where it is",
     "const api = mount({ items: '.item', current: '.item.on' });"
     " api.redraw(() => drawn(3));",
     {"focused": None}),
    ("a list in a disposed module listens through its owner's scope",
     "const said = [];"
     " mount({ items: '.item', current: '.item.on',"
     "  listeners: { on(target, ev, fn) { said.push(ev);"
     "                target.addEventListener(ev, fn); } } });"
     " out.said = said.sort();",
     {"said": ["focusin", "keydown"]}),
    ("Enter does what a click on the item does",
     "mount({ items: '.item', current: '.item.on' });"
     " key(item('a'), 'Enter'); key(item('c'), ' ');",
     {"clicks": ["a", "c"], "commits": []}),
    ("Enter on the chosen item commits, where choosing twice commits",
     "mount({ items: '.item', current: '.item.on',"
     "  commit: (i) => commits.push(i.id) });"
     " key(item('b'), 'Enter'); key(item('a'), 'Enter');",
     {"clicks": ["a"], "commits": ["b"]}),
    ("a key on a control inside an item is that control's",
     "mount({ items: '.item', current: '.item.on' });"
     " key(menu, 'Enter'); key(menu, 'ArrowDown');",
     {"clicks": [], "focused": None, "stops": [-1, 0, -1]}),
    ("redrawn with the keys elsewhere, settle puts the stop on the chosen item",
     "const api = mount({ items: '.item', current: '.item.on' });"
     " key(item('b'), 'ArrowDown'); document.activeElement.blur();"
     " items().forEach((i) => { i.tabIndex = -1; }); api.settle();",
     {"stops": [-1, 0, -1]}),
    ("settled with the keys on an item, the stop stays with them",
     "const api = mount({ items: '.item', current: '.item.on' });"
     " key(item('b'), 'ArrowDown'); api.settle();",
     {"stops": [-1, -1, 0], "focused": "c"}),
    ("focus reaching an item moves the stop to it",
     "mount({ items: '.item', current: '.item.on' });"
     " item('c').focus();",
     {"stops": [-1, -1, 0]}),
]


@pytest.mark.parametrize("what,steps,leaves", _ROWS,
                         ids=[r[0] for r in _ROWS])
def test_one_tab_stop_the_arrows_and_enter_as_a_click(what, steps, leaves):
    """MUTATIONS THIS MUST FAIL AGAINST: the stop on every item; the arrows
    landing on an item not drawn; a control inside an item a stop whatever
    its item; a redraw leaving the keys where they fell, or on the item
    when they were in a control inside it, or that control's cursor
    moved; Enter running
    anything but the item's click; Enter on the chosen item clicking where a
    commit is given; a key on a control inside an item taken as the
    item's."""
    out = run_node([MODULE], _PAGE + steps + """
        console.log(JSON.stringify(Object.assign(out,
            { stops: stops(), focused: focused(), clicks, commits })));
    """, dom=f'<ul id="list">{"".join(_ITEMS)}</ul>')
    assert {k: out[k] for k in leaves} == leaves, what
