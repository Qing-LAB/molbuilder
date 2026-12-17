"""The one tab strip -- ``lib/tab-strip.js`` (ui-contract.md § 4.1).

Every strip of tabs in the app is mounted by it, so its keyboard is every
strip's keyboard.  Under guard, each named for its failure:

* ONE TAB STOP -- the selected tab is the only one Tab reaches, or a strip of
  seven costs seven presses to cross;
* the ARROW KEYS move the selection, wrapping, and pass over a tab that is
  hidden or disabled -- a key that lands on a tab nobody can see selects
  nothing a person can read;
* each tab and its panel paired by id, the panel shown by ``hidden`` alone.

The module runs on a page's DOM (`support.node_esm.run_node`, ``dom``): the strip
as markup, the keys as the browser's own events.
"""
from __future__ import annotations

from support.node_esm import LIB, run_node

MODULE = LIB / "tab-strip.js"

#: A STRIP AS A PAGE WRITES IT: three tabs, the second selected, the third
#: disabled, each naming its panel.
_PAGE = """
<div id="strip">
  <button role="tab" data-tab="a" aria-controls="p-a">A</button>
  <button role="tab" data-tab="b" aria-controls="p-b"
          aria-selected="true">B</button>
  <button role="tab" data-tab="c" aria-controls="p-c" disabled>C</button>
</div>
<div id="p-a"></div><div id="p-b"></div><div id="p-c"></div>
"""

_DRIVE = r"""
const tabs = [...document.querySelectorAll('[role="tab"]')];
const panels = ["p-a", "p-b", "p-c"].map((id) => document.getElementById(id));
const changes = [];
window.molbuilder.tabStrip.mount(document.getElementById("strip"), {
    onChange: (name, meta) => changes.push([name, !!meta.byUser]) });
const snap = () => ({
    selected: tabs.map((t) => t.getAttribute("aria-selected")),
    stops: tabs.map((t) => t.tabIndex),
    shown: panels.filter((p) => !p.hidden).map((p) => p.id),
});
const out = { mounted: snap(),
              labelled: panels[0].getAttribute("aria-labelledby")
                        === tabs[0].id && !!tabs[0].id };
const key = (t, k) => t.dispatchEvent(
    new KeyboardEvent("keydown", { key: k, bubbles: true, cancelable: true }));
key(tabs[1], "ArrowRight");          // c is disabled: wraps to a
out.right = snap();
out.focusRight = document.activeElement.dataset.tab;
key(tabs[0], "End");
out.end = snap();
out.changes = changes;
console.log(JSON.stringify(out));
"""


def test_one_tab_stop_and_the_arrow_keys_over_what_can_be_chosen():
    out = run_node([MODULE], _DRIVE, dom=_PAGE)
    # MOUNTED as the markup says: b selected, the one tab stop, its panel.
    assert out["mounted"] == {"selected": ["false", "true", "false"],
                              "stops": [-1, 0, -1], "shown": ["p-b"]}
    assert out["labelled"], "the panel is not labelled by its tab"
    # ArrowRight from b passes the disabled c and wraps to a.
    assert out["right"] == {"selected": ["true", "false", "false"],
                            "stops": [0, -1, -1], "shown": ["p-a"]}
    assert out["focusRight"] == "a"
    # End is the last tab that can be chosen: b.
    assert out["end"]["selected"] == ["false", "true", "false"]
    assert out["changes"] == [["a", True], ["b", True]]
