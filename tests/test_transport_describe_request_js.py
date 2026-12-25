"""The shared sender sends a tab's request through the door the tab names,
with the fields the tab hands it, and asks of none what the door does not
need (`web/handover-procedure.md`: the shared library compares no kind).

THE SILENT FAILURE.  The sender (`lib/task-handover.js`) choosing the door
or copying the fields by the kind's name: until 2.65.0 it did, so a field
it did not list -- until 2026-10-11 the electrode rename, `swap_electrodes`
-- never reached the describe door.  What this file guards is the library:
it sends through the door it is handed, every field as given, and asks for
what that door needs before sending anything.  Which fields a tab hands it
is that tab's (`transport/core.js` hands Describe's body whole); a browser
reads that composition (the F9 e2e), not this file.

Category: API -- the sender runs in node (`support.node_esm.run_node`), its request
answered by the app's own route (`support.node_esm.served`) and read back.  No
engine is involved, so each door refuses, by its own rule: the describe door
a junction no relaxation wrote, the hand-over door a SIESTA calculation with
no pseudopotential to start from.  An accepted request is the browser's to
follow: Describe on a junction a real relaxation wrote
(`test_transport_on_a_real_junction_e2e.py`), and a hand-over's files
written by its door (`test_build_e2e.py`, Send to Task setup).
What is read here of an answer is the sender's own rule for a refusal: the
door's sentence, word for word, and nothing written.
"""
from __future__ import annotations

import json

import pytest

from support.envelope import envelope
from support.node_esm import LIB, run_node, served

_SENDER = LIB / "task-handover.js"
#: The one reader of a server's answer, which the page's header loads before
#: any click can send (`web/ui-contract.md` § 12).
_READER = LIB / "server.js"
#: ...and the one path door, which it loads beside it (`web/runtime.md` § 3).
_PATH_DOOR = LIB / "path-utils.js"

pytestmark = pytest.mark.module

_JUNCTION = "P/optimization/R/01_x/run-0"

# (the door handed to the sender, its kind, the fields its description
# carries): a door that writes the description itself, named by the route it
# asks -- the describe door's URL; its words the test's own, since what is
# guarded is the door the sender is handed, never the words a tab says
# while it sends -- with the rename among its fields; and the hand-over door
# every tab of a structure sends through.
ROWS = [
    pytest.param({"url": "/api/transport/describe",
                  "doing": "sending",
                  "checked": "checked:",
                  "next": "then"},
                 "transport",
                 {"junction": _JUNCTION, "bias": [0.0], "stages": {},
                  "shared": {}, "swap_electrodes": True},
                 id="a-writing-door"),
    pytest.param("handover", "vibration",
                 {"structure": envelope(["H", "H"], [[0, 0, 0],
                                                     [0, 0, 0.74]]),
                  "params": {"temperature_k": 1}},
                 id="the-hand-over-door"),
]


@pytest.fixture
def dest(isolated_projects_root):
    """The folder the tab names -- the sidebar's, so one that is there --
    under this test's projects tree (`isolated_projects_root`)."""
    folder = isolated_projects_root / "P" / "transport" / "T"
    folder.mkdir(parents=True)
    return str(folder)


def _send(app_at, dest, door, calculation, fields):
    """What the sender sent through ``door`` with ``fields``, the sidebar's
    folder ``dest``; what the door answered; and what the sender said.  The
    sidebar's file layer answers its folder and nothing else: a write
    through it fails the run."""
    choice = json.dumps({"door": door, "calculation": calculation,
                         "fields": fields, "dest": dest})
    return run_node([_READER, _PATH_DOOR, _SENDER], f"""
        const choice = {choice};
        const projects = {{
            getCurrentDir: () => choice.dest,
            relativeToProjects: () => "P/transport/T",
            refresh: async () => ({{ ok: true }}),
        }};
        const handover = window.molbuilder.taskHandover;
        // THE DOOR HANDED TO THE SENDER: its road after the send a
        // function of the answer, as every door's is.
        const door = choice.door === "handover" ? handover.HANDOVER
            : {{...choice.door, next: () => choice.door.next}};
        const said = [];
        await handover.send({{
            projects, say: (tone, words) => said.push([tone, words]),
            engine: "siesta",
            calculation: choice.calculation, door, fields: choice.fields,
        }});
        const c = __calls[0];
        console.log(JSON.stringify({{
            sent: c ? {{ url: c.url, body: c.body }} : null, said,
            answer: __answered[0] || null }}));
    """, globals_js=served(app_at))


@pytest.mark.parametrize("door,calculation,fields", ROWS)
def test_the_request_goes_through_the_tabs_door_with_its_fields(
        app_at, dest, door, calculation, fields):
    got = _send(app_at, dest, door, calculation, fields)
    sent = got["sent"]
    assert sent["url"] == (door["url"] if isinstance(door, dict)
                           else "/api/task-setup/handover")
    # EVERY FIELD AS THE TAB GAVE IT -- the rename included.
    for key, value in fields.items():
        assert sent["body"][key] == value, key
    assert sent["body"]["calculation"] == calculation
    # THE FOLDER THE DOOR WRITES INTO (`engines/transport-tab.md` § 4).
    assert sent["body"]["dest"] == dest
    # THE DOOR'S REFUSAL, in its words, is the sender's last.
    assert got["answer"]["ok"] is False, got["answer"]
    assert got["said"][-1] == ["error", got["answer"]["error"]]


def test_a_field_the_door_needs_is_asked_for_before_anything_is_sent(
        app_at, dest):
    """The hand-over door needs a structure -- a description is OF one --
    and says so in its words, sending nothing (`handover-procedure.md`)."""
    got = _send(app_at, dest, "handover", "vibration", {"params": {}})
    assert got["sent"] is None
    assert got["said"] == [["warn", "Load a structure first — a description "
                                    "is of something."]]
