"""Setting this machine up from the browser — `this-machine.md`.

The format is the hard part. The alternative is running `notify-token`,
copying the JSON, reaching the machine that runs the jobs, `mkdir -p -m 700`,
pasting, `chmod 600`, and remembering the directory: **four chances to be
wrong and every one fails silently**, because absent or malformed means no
notifier, which looks exactly like never having set it up. A wrong-path defect
on 2026-08-27 came from precisely that.

**This is not the listener.** `notify.py` is the public receiving end — one
route, no session, append-only. This is login-gated, writes files, and reads
local config. Keeping them apart keeps that boundary readable.

**And it does not touch § 1's split.** That rule is about what *travels*.
Writing the non-travelling half, on the machine it belongs to, is putting a
secret where the contract says it lives.
"""
from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from molbuilder.web.app import create_app

CH = "/api/notify/channels"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    app = create_app(config={"rate_limit": {"enabled": False}})
    # ASK THE DOOR for the path.  Taken from the monitor's own resolver, each
    # test taking `path` from this fixture also proves the page writes where
    # the reader reads.
    from molbuilder.monitor import default_notify_path
    return app.test_client(), default_notify_path()


SECRET = "s3cr3t-value-nobody-should-see"
#: A Slack-shaped address.  The tail is what a masked view keeps and the rest
#: is what it must drop -- for this kind the URL IS the credential.
WEBHOOK = "https://hooks.slack.com/services/T0/B0/AbCdEfGhIjKlMnOp"


def _row(c, name):
    for r in c.get(CH).get_json()["channels"]:
        if r["name"] == name:
            return r
    return None


# --------------------------------------------------------------------- #
#  the secret goes in and never comes back                               #
# --------------------------------------------------------------------- #

def test_the_key_is_never_readable_back(client):
    """**A settings page that can show you a secret is one that can leak
    one**, and there is no reason to: you are setting it, not consulting it.
    The page reports only *whether* a key is present."""
    c, _ = client
    c.put(CH + "/lab", json={"url": "https://x/api/seg", "key": SECRET})
    for resp in (c.get(CH),
                 c.put(CH + "/lab",
                       json={"url": "https://x/api/seg", "key": SECRET})):
        assert SECRET not in resp.get_data(as_text=True)
    assert _row(c, "lab")["has_key"] is True


def test_a_webhook_address_is_masked_because_it_IS_the_credential(client):
    """For a Slack webhook the address IS the credential, so no stored URL
    is returned in full.

    Enough survives to tell two webhooks apart; nowhere near enough to use.
    """
    c, _ = client
    c.put(CH + "/slack", json={"url": WEBHOOK})
    r = c.get(CH)
    # THE STATUS FIRST.  A 404 would make every `not in body` below pass
    # against Flask's error page, pinning nothing -- which is what
    # `test_negative_body_assert_lint` exists to catch, and did (2026-09-01).
    assert r.status_code == 200
    body = r.get_data(as_text=True)
    assert "T0/B0" not in body, "the secret path is still being handed out"
    assert WEBHOOK not in body
    row = _row(c, "slack")
    assert "hooks.slack.com" in row["where"], "which service is not a secret"
    assert row["where"].endswith("MnOp"), "a tail, so two can be told apart"


def test_every_address_is_masked_even_a_listeners(client):
    """**Masking only the kind that needs it is a rule that can be
    defeated.** The kind is derived from whether a key is stored, so a Slack
    url saved with a key in the box would be classed a listener and printed
    whole — the exact secret this is protecting.

    A listener address loses nothing by it: the tail still names the segment,
    the listener section shows the route in full, and an address is proved by
    testing rather than by reading.
    """
    c, _ = client
    c.put(CH + "/lab", json={"url": "https://qlab:8888/api/GfmVt99",
                             "key": SECRET})
    c.put(CH + "/mislabelled", json={"url": WEBHOOK, "key": SECRET})
    assert _row(c, "lab")["where"] == "https://qlab:8888/…Vt99"
    r = c.get(CH)
    assert r.status_code == 200
    body = r.get_data(as_text=True)
    assert "T0/B0" not in body, "a mislabelled webhook was printed whole"


def test_the_kind_this_page_shows_is_the_one_the_SENDER_will_use(client):
    """There are three wire formats (`run-reports.md` § 4.1b) and having a
    key cannot tell Slack from Discord, so this page reports
    `monitor.channel_kind`, the SAME function that chooses the envelope."""
    from molbuilder.monitor import channel_kind
    c, path = client
    c.put(CH + "/team", json={"url": WEBHOOK})
    c.put(CH + "/lab", json={"url": "https://qlab/api/x", "key": SECRET})
    c.put(CH + "/chat", json={"url": "https://discord.com/api/webhooks/1/tok",
                              "kind": "discord"})
    assert _row(c, "team")["kind"] == "slack"       # off the host
    assert _row(c, "lab")["kind"] == "molbuilder"
    assert _row(c, "chat")["kind"] == "discord"     # declared
    # And what the page shows is what the SENDER reads -- one function, not
    # a page-side lookalike.
    stored = json.loads(path.read_text())["channels"]
    for name in ("team", "lab", "chat"):
        assert _row(c, name)["kind"] == channel_kind(stored[name])


def test_a_declared_kind_is_stored_and_a_cleared_one_is_removed(client):
    """A channel edited from Discord to Slack must not keep the old
    envelope with the new address -- so an absent `kind` CLEARS a stored
    one rather than leaving it standing."""
    c, path = client
    c.put(CH + "/x", json={"url": "https://relay.example/hook",
                           "kind": "discord"})
    assert json.loads(path.read_text())["channels"]["x"]["kind"] == "discord"
    c.put(CH + "/x", json={"url": "https://relay.example/hook"})
    assert "kind" not in json.loads(path.read_text())["channels"]["x"]
    assert _row(c, "x")["kind"] == "molbuilder"     # back to the host's word


def test_a_misspelled_kind_is_refused_by_name(client):
    """Named and wrong is not the same as absent: absent means *read it off
    the host*, and a typo taking that default would send a Slack-shaped body
    to Discord and earn a 400 nobody could trace back to a spelling."""
    c, _ = client
    r = c.put(CH + "/x", json={"url": WEBHOOK, "kind": "discrod"})
    assert r.status_code == 400
    assert "discord" in r.get_json()["error"]


def test_the_file_is_written_0600_in_a_0700_directory(client):
    """Through `write_secret_file`, which sets the mode on the descriptor
    **before the first byte** — so the secret is never briefly on disk at a
    looser one. That was a real window until 2026-08-27."""
    c, path = client
    c.put(CH + "/lab", json={"url": "https://x/api/seg", "key": SECRET})
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert json.loads(path.read_text())["channels"]["lab"]["key"] == SECRET


def test_a_loose_file_is_said_in_the_doctors_sentence_a_tight_one_not(
        client):
    """`web/this-machine.md` § 3, `configuration.md` § 2.1b: the channels
    file's mode is judged by the doctor's row for it -- looser than 0600,
    its one sentence with the chmod to fix it; tighter, no finding.  THE
    FAILURE IT CATCHES: the channels state without the doctor's sentence --
    the page then left judging a raw mode itself (its page test:
    `test_this_machine_e2e.py`)."""
    import os
    c, path = client
    c.put(CH + "/lab", json={"url": "https://a/api/seg"})
    os.chmod(path, 0o644)
    said = c.get(CH).get_json().get("mode_finding")
    assert said and "chmod 0600" in said and str(path) in said, said
    os.chmod(path, 0o400)
    assert c.get(CH).get_json().get("mode_finding") == "", (
        "a file tighter than 0600 is no finding")


def test_it_writes_where_the_MONITOR_reads(client):
    """The one property that makes this worth having. The card once said
    `~/.molbuilder/notify` while the monitor read `config_dir()/notify`, and
    following it put the file where nothing looks — silently.

    The path comes from the monitor's own function, so the page and the
    process that reads the file on a compute node cannot disagree.
    """
    from molbuilder.monitor import default_notify_path, load_channels
    c, path = client
    c.put(CH + "/lab", json={"url": "https://x/api/seg", "key": SECRET})
    assert Path(c.get(CH).get_json()["path"]) == default_notify_path() == path
    assert path.exists()
    # AND IT PARSES AS WHAT THE MONITOR EXPECTS.  Same directory but a shape
    # the reader rejects would fail in exactly the same silence.
    # `load_channels()` takes no path: it reads its own resolver, which is
    # the point being made here.
    assert list(load_channels()) == ["lab"]


# --------------------------------------------------------------------- #
#  what it refuses, and what it reports                                  #
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("body,why", [
    ({}, "no url"),
    ({"url": ""}, "empty url"),
    ({"url": "devbox:8888/api/x"}, "no scheme -- would not parse as a url"),
    ({"url": "ftp://x/api"}, "a scheme nothing here speaks"),
    ({"url": "http://hooks.slack.com/services/T0/B0/AbCdEfGhIjKlMnOp"},
     "a slack address over http -- its credential unencrypted"),
    ({"url": "http://discord.com/api/webhooks/1/AbCdEfGhIjKlMnOp"},
     "a discord address over http -- its credential unencrypted"),
    ({"url": "http://relay.example/AbCdEfGhIjKlMnOp", "kind": "slack"},
     "declared slack, over http"),
    ({"url": "https://hooks.slack.com/services/T0/B0/AbCd EfGh"},
     "a space in the address"),
    ({"url": "https:///AbCdEfGhIjKlMnOp"}, "no host"),
])
def test_a_url_that_could_not_work_is_refused(client, body, why):
    """`run-reports.md` § 3: a save refuses an address the monitor would not
    send to, by the monitor's own rule -- and **never quotes it back**: for
    Slack and Discord the address is the credential.

    MUTATIONS THIS MUST FAIL AGAINST: the save keeping its own scheme
    check (the http Slack and Discord rows written); the refusal quoting
    the address."""
    c, path = client
    r = c.put(CH + "/lab", json=body)
    assert r.status_code == 400, why
    assert not path.exists(), f"{why} still wrote a file"
    url = body.get("url") or ""
    if url:
        assert url not in r.get_data(as_text=True), why
        assert "AbCdEf" not in r.get_data(as_text=True), why


def test_a_listener_may_be_http_on_a_host_you_trust(client):
    """`run-reports.md` § 3: a molbuilder listener signs its reports and its
    key never travels, so ``http://`` on a host you trust is an address the
    monitor sends to -- and the save keeps it.

    MUTATION THIS MUST FAIL AGAINST: the rule refusing every ``http://``."""
    c, path = client
    r = c.put(CH + "/lab", json={"url": "http://127.0.0.1:8888/api/seg",
                                 "key": SECRET})
    assert r.status_code == 200, r.get_json()
    from molbuilder.monitor import load_channels
    assert list(load_channels()) == ["lab"]


def test_a_stored_address_the_monitor_skips_is_named_by_its_fault(client):
    """A file written by hand, or before 2.27.1, can hold an address the
    monitor skips.  THE SILENT FAILURE: the page listing it as a channel and
    Test answering *no channel called 'lab'* -- or naming the fault by
    quoting the address, the credential.

    MUTATION THIS MUST FAIL AGAINST: Test not asking the stored channel's
    fault (its old *not set up* answer)."""
    c, path = client
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"channels": {"lab": {"url": WEBHOOK.replace(
        "https://", "http://")}}}))
    state = c.get(CH).get_json()
    # ITS FAULT ON ITS OWN ROW, the file itself sound (`this-machine.md` § 3).
    assert state["channels"][0]["usable"] is False, state
    assert "its credential" in state["channels"][0]["skipped"], state
    assert state["problem"] == "", state["problem"]
    r = c.post(CH + "/lab/test")
    assert r.status_code == 400, r.get_json()
    assert "its credential" in r.get_json()["error"], r.get_json()
    assert "AbCdEf" not in r.get_data(as_text=True)


def test_a_failed_test_says_what_failed_never_the_address(client):
    """`run-reports.md` § 3.1, *nothing quotes an address back*: a send that
    fails is said by what failed.  THE SILENT FAILURE: the exception's own
    text, which quotes the address it was sent to -- for Slack and Discord
    the credential -- shown on the page.  A real refused connection, on a
    port of this host nothing listens on.

    MUTATION THIS MUST FAIL AGAINST: the answer built from the exception's
    text."""
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    c, _ = client
    c.put(CH + "/lab", json={"url": f"http://127.0.0.1:{port}/api/SECRETSEG",
                             "key": SECRET})
    r = c.post(CH + "/lab/test")
    got = r.get_json()
    assert got["reached"] is False, got
    assert got["error"] == ("could not reach it: the connection was "
                            "refused"), got
    assert "SECRETSEG" not in r.get_data(as_text=True)


@pytest.mark.parametrize("name", ["has space", "a/b", "", "x" * 65, "a.b"])
def test_a_name_that_could_not_travel_is_refused(client, name):
    """A name is written into a job request and read back out of one, and it
    is rendered into the monitor's command line. Anything outside the rule
    would mean one thing in the file and another in the shell."""
    c, path = client
    r = c.put(CH + "/" + name, json={"url": "https://x/api/seg"})
    assert r.status_code in (400, 404, 405), name
    assert not path.exists()


def test_a_malformed_file_is_REPORTED_not_hidden(client):
    """Absent and malformed both mean no notifier, and they look identical
    from the outside — which is the whole reason this page exists. It says
    which one it found."""
    c, path = client
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    got = c.get(CH).get_json()
    assert got["channels"] == []
    assert "invalid JSON" in got["problem"]


def test_the_old_single_destination_file_is_named_as_such(client):
    """`{"url": ...}` parses, so "no channels" would be indistinguishable
    from an empty machine. The page says what it is looking at."""
    c, path = client
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"url": WEBHOOK, "key": SECRET}))
    got = c.get(CH).get_json()
    assert "old single-destination file" in got["problem"]
    assert SECRET not in c.get(CH).get_data(as_text=True)


def test_a_key_is_optional_because_slack_needs_none(client):
    """Slack and Discord put the credential in the URL itself. A page that
    demanded a key would refuse a channel the contract explicitly
    supports (`run-reports.md` § 3)."""
    c, path = client
    r = c.put(CH + "/slack", json={"url": WEBHOOK})
    assert r.status_code == 200
    assert _row(c, "slack")["has_key"] is False
    assert "key" not in json.loads(path.read_text())["channels"]["slack"]


def test_absent_is_reachable_without_a_shell(client):
    """**Absent is off**, and off is a state a person is entitled to reach
    from the page that set it up."""
    c, path = client
    c.put(CH + "/lab", json={"url": "https://x/api/seg"})
    assert path.exists()
    assert c.delete(CH + "/lab").get_json()["channels"] == []
    # and deleting nothing is not an error
    assert c.delete(CH + "/lab").status_code == 200


# --------------------------------------------------------------------- #
#  the merges — across channels, and within one                          #
# --------------------------------------------------------------------- #

def test_saving_one_channel_leaves_the_others_alone(client):
    """**The reason the file is a map at all.** One destination per machine
    meant configuring Slack silently replaced the listener you were using
    (user, 2026-08-31). A whole-file write here would reintroduce that as a
    data loss rather than a limitation."""
    c, path = client
    c.put(CH + "/lab", json={"url": "https://qlab/api/x", "key": SECRET})
    c.put(CH + "/slack", json={"url": WEBHOOK})
    stored = json.loads(path.read_text())["channels"]
    assert sorted(stored) == ["lab", "slack"]
    assert stored["lab"]["key"] == SECRET


def test_a_url_only_save_KEEPS_the_key(client):
    """**Two correct decisions making a trap between them, found by a round
    trip on 2026-08-27.**

    The page clears the key field after every save — correctly, because a
    secret left in the DOM is one that ends up in a screenshot. So the
    ordinary next action, fixing a typo in the address and saving again,
    arrived with no key and wiped the one on disk. Reports then stop, and
    **silently**: an unsigned report gets the listener's 404 and the
    notifier swallows it.

    An empty key means *leave it alone*. Dropping one deliberately —
    switching to a Slack url that needs none — is Remove and then save.
    """
    c, path = client
    c.put(CH + "/lab", json={"url": "https://a/api/seg", "key": SECRET})
    c.put(CH + "/lab", json={"url": "https://b/api/seg"})
    doc = json.loads(path.read_text())["channels"]["lab"]
    assert doc["url"] == "https://b/api/seg", "the url did not change"
    assert doc["key"] == SECRET, "the key was destroyed by a url-only save"
    assert _row(c, "lab")["has_key"] is True


def test_a_new_key_still_replaces_the_old_one(client):
    """*Leave it alone* must not become *cannot be changed*."""
    c, path = client
    c.put(CH + "/lab", json={"url": "https://a/api/seg", "key": SECRET})
    c.put(CH + "/lab", json={"url": "https://a/api/seg", "key": "another"})
    assert json.loads(path.read_text())["channels"]["lab"]["key"] == "another"


def test_remove_then_save_is_how_a_key_is_DROPPED(client):
    """The deliberate path, since a blank field no longer means delete."""
    c, path = client
    c.put(CH + "/lab", json={"url": "https://a/api/seg", "key": SECRET})
    c.delete(CH + "/lab")
    c.put(CH + "/lab", json={"url": WEBHOOK})
    assert "key" not in json.loads(path.read_text())["channels"]["lab"]
    assert _row(c, "lab")["has_key"] is False


def test_a_save_UPDATES_it_does_not_replace(client):
    """**The general form of the key bug, found by widening the review.**

    Writing a fresh `{url, key}` destroyed everything else the channel held.
    A `headers` block — which `monitor.load_channels` reads and this page
    has no input for — vanished the first time anybody edited the url here,
    exactly as the key did.

    So a save writes the fields it manages over whatever is there. That
    also means a field added to this file LATER cannot be dropped by a page
    that predates it, which is the property worth having rather than a
    second special case.
    """
    c, path = client
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"channels": {"lab": {
        "url": "https://a/x", "key": SECRET,
        "headers": {"Authorization": "Bearer T"},
        "a_field_this_page_never_heard_of": 42}}}))
    c.put(CH + "/lab", json={"url": "https://a/CHANGED"})
    doc = json.loads(path.read_text())["channels"]["lab"]
    assert doc["url"] == "https://a/CHANGED", "the url did not update"
    assert doc["key"] == SECRET
    assert doc["headers"] == {"Authorization": "Bearer T"}
    assert doc["a_field_this_page_never_heard_of"] == 42


def test_saving_over_the_old_file_CLEARS_the_retired_top_level_keys(client):
    """The single-destination file kept `url` / `key` / `headers` at the top
    level. Once the file has a `channels` map nothing reads them, so leaving
    them behind leaves a live credential in a file whose whole purpose is
    holding one deliberately — and makes the page's own message ("save a
    channel below and it becomes a named one") false.

    Narrow on purpose: the merge rule says a field added LATER survives a
    page that predates it, and it still does. These three are not unknown
    fields, they are the previous format's, by name.
    """
    c, path = client
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "url": WEBHOOK, "key": SECRET,
        "headers": {"Authorization": "Bearer T"}}))
    c.put(CH + "/slack", json={"url": WEBHOOK})
    doc = json.loads(path.read_text())
    assert list(doc) == ["channels"], f"the retired shape survived: {doc}"
    assert SECRET not in path.read_text()
    assert c.get(CH).get_json()["problem"] == "", \
        "the page still calls it the old file after converting it"


def test_a_field_this_page_never_heard_of_still_survives(client):
    """The other side of the same coin, and the reason the clear above is
    keyed by name rather than by "anything not `channels`"."""
    c, path = client
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"channels": {},
                                "something_added_later": 42}))
    c.put(CH + "/slack", json={"url": WEBHOOK})
    assert json.loads(path.read_text())["something_added_later"] == 42


def test_a_changed_address_drops_the_old_verdict(client):
    """A green tick beside a channel nobody has reached at its new address
    is the page lying about the one thing it exists to prove."""
    c, path = client
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"channels": {"lab": {
        "url": "https://a/x", "tested_ok": True, "tested_at": 1.0}}}))
    c.put(CH + "/lab", json={"url": "https://a/CHANGED"})
    assert _row(c, "lab")["tested_ok"] is None


def test_a_malformed_file_can_still_be_FIXED_from_the_page(client):
    """Preserving what is there must not mean being stuck with a file that
    cannot be parsed. Unreadable reads as empty, so a save writes a fresh
    valid one rather than refusing."""
    c, path = client
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json at all")
    r = c.put(CH + "/lab", json={"url": "https://a/api/seg", "key": SECRET})
    assert r.status_code == 200
    assert json.loads(path.read_text())["channels"]["lab"]["key"] == SECRET
    assert c.get(CH).get_json()["problem"] == ""


# --------------------------------------------------------------------- #
#  it writes here, always                                                 #
# --------------------------------------------------------------------- #

def test_the_launch_mode_does_not_gate_the_write(tmp_path, monkeypatch):
    """A `submit` machine is a machine with a scheduler
    (`configuration.md` § 4) -- a login node, which is exactly where the
    file belongs.  The route read it as *"the jobs run somewhere I cannot
    reach"* and refused to save from 2026-08-27 until 2026-09-01.

    **Every config file molbuilder manages is saved on the machine molbuilder
    runs on** (user, 2026-09-01).  Nothing about the launch mode changes that.
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    cfgdir = tmp_path / ".config/molbuilder"
    cfgdir.mkdir(parents=True)
    (cfgdir / "molbuilder.json").write_text(
        json.dumps({"launch": {"mode": "submit"}}))
    monkeypatch.chdir(tmp_path)
    c = create_app(config={"rate_limit": {"enabled": False}}).test_client()
    r = c.put(CH + "/lab", json={"url": "https://qlab/api/x", "key": SECRET})
    assert r.status_code == 200, "a scheduler on this box refused the write"
    from molbuilder.monitor import default_notify_path
    assert default_notify_path().exists()
    body = c.get(CH).get_json()
    assert body["channels"][0]["name"] == "lab"
    for gone in ("execution_mode", "can_write_here"):
        assert gone not in body, f"the route still reports {gone}"



# --------------------------------------------------------------------- #
#  the test report — the only check that exercises the whole path         #
# --------------------------------------------------------------------- #

def test_testing_a_channel_that_is_not_set_up_says_so(client):
    c, _ = client
    r = c.post(CH + "/nope/test")
    assert r.status_code == 404
    assert "nope" in r.get_json()["error"]


def test_the_test_button_sends_what_the_MONITOR_would_send(client,
                                                           monkeypatch):
    """**A second implementation here could pass while the real one failed**
    -- and for Discord it did, twice over: no `User-Agent` (403 at
    Cloudflare) and no `content`/`embeds` (400 at Discord).

    It sends for real, to a recording stand-in, and compares
    the bytes against `monitor.webhook_request` -- the producer both senders
    call (`run-reports.md` § 4.1b)."""
    import urllib.request
    from molbuilder import monitor as M

    c, _ = client
    c.put(CH + "/chat", json={"url": "https://discord.com/api/webhooks/1/t",
                              "kind": "discord"})
    c.put(CH + "/lab", json={"url": "https://qlab/api/seg", "key": SECRET})

    seen = {}

    class _Resp:
        status = 204
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def close(self): pass

    def _fake(req, timeout=None, **kw):
        seen["url"] = req.full_url
        seen["body"] = req.data
        seen["headers"] = {k.lower(): v for k, v in req.headers.items()}
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake)

    # -- the Discord channel: an embed, and a real User-Agent --------------
    assert c.post(CH + "/chat/test").status_code == 200
    body = json.loads(seen["body"])
    assert "embeds" in body, (
        "Discord ignores a bare `text` and refuses a body with neither "
        "`content` nor `embeds`: " + repr(sorted(body)))
    ua = seen["headers"].get("User-agent".lower()) or ""
    assert ua and "python-urllib" not in ua.lower(), (
        "Discord's edge answers a default urllib User-Agent with 403 "
        "(Cloudflare 1010): " + repr(ua))
    assert "x-molbuilder-signature" not in seen["headers"], (
        "a signature means nothing to Discord and is not sent there")

    # -- the listener: the record, whole, signed by the monitor's own rule -
    assert c.post(CH + "/lab/test").status_code == 200
    rec = json.loads(seen["body"])
    assert rec["state"] == "test" and rec["run"] == "notify-setup-test"
    ts = seen["headers"]["x-molbuilder-timestamp"]
    assert (seen["headers"]["x-molbuilder-signature"]
            == M.sign_report(SECRET, ts, seen["body"])), (
        "the signature is not the one the listener verifies")


def test_a_404_is_explained_rather_than_reported_bare(client, monkeypatch):
    """**The listener refuses everything the same way** so a stranger cannot
    tell the gates apart — which means it cannot tell YOU apart either. A
    bare "404" would send a person hunting the wrong thing, so all the
    possibilities are named."""
    c, _ = client
    c.put(CH + "/lab", json={"url": "https://x/api/seg", "key": SECRET})
    import urllib.error
    import urllib.request

    def _404(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", _404)
    got = c.post(CH + "/lab/test").get_json()
    assert got["ok"] is False and got["status"] == 404
    for phrase in ("route segment", "key"):
        assert phrase in got["error"], f"the refusal does not mention {phrase}"


def test_unreachable_is_distinguished_from_refused(client, monkeypatch):
    """*Could not connect* and *was refused* send a person to two completely
    different places, so they are two different answers."""
    c, _ = client
    c.put(CH + "/lab", json={"url": "https://x/api/seg"})
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no route")))
    got = c.post(CH + "/lab/test").get_json()
    assert got["reached"] is False
    assert "could not reach it" in got["error"]


def test_the_verdict_is_remembered_so_task_setup_can_show_it(client,
                                                             monkeypatch):
    """A name with no evidence behind it is exactly the silent failure this
    area keeps producing. The tick list shows what the last test said."""
    c, _ = client
    c.put(CH + "/lab", json={"url": "https://x/api/seg"})
    import urllib.request

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Resp())
    assert c.post(CH + "/lab/test").get_json()["ok"] is True
    row = _row(c, "lab")
    assert row["tested_ok"] is True and row["tested_at"]


# --------------------------------------------------------------------- #
#  every answer, from every verb, is safe to look at                     #
# --------------------------------------------------------------------- #

class _Ok:
    """A urlopen answer that succeeded, as a context manager."""
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("verb,path,body,reachable", [
    ("get",    CH,               None, None),
    ("put",    CH + "/lab",      {"url": "https://a/api/seg"}, None),
    ("delete", CH + "/other",    None, None),
    # BOTH BRANCHES of the test route, and it has to be both: a fake that
    # only ever throws exercises the failure return and leaves the success
    # return -- the one that was actually wrong -- untouched.  Mutation
    # testing caught exactly that on 2026-08-31.
    ("post",   CH + "/lab/test", None, True),
    ("post",   CH + "/lab/test", None, False),
])
def test_every_answer_carries_the_WHOLE_state(client, verb, path, body,
                                              reachable, monkeypatch):
    """**Found in the browser, 2026-08-31.**

    The page repaints from whatever the response carries, so a mutation that
    replied with a narrower object left the painter reading fields that were
    not there: after a test the card read *"2 channels in undefined"*,
    because `path` was in the GET's answer and in no other.

    A response is the state or it is a trap for the next painter, so every
    route answers through one function.
    """
    import urllib.request
    if reachable is True:
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Ok())
    elif reachable is False:
        monkeypatch.setattr(
            urllib.request, "urlopen",
            lambda *a, **k: (_ for _ in ()).throw(OSError("no route")))
    c, _ = client
    c.put(CH + "/lab", json={"url": "https://a/api/seg"})
    c.put(CH + "/other", json={"url": WEBHOOK})
    got = getattr(c, verb)(path, json=body).get_json()
    for field in ("path", "channels", "problem", "mode_finding"):
        assert field in got, f"{verb} {path} omitted {field!r}"


@pytest.mark.parametrize("verb,path,body", [
    ("get",    CH,             None),
    ("put",    CH + "/lab",    {"url": "https://a/api/seg"}),
    ("delete", CH + "/other",  None),
    ("post",   CH + "/lab/test", None),
])
def test_no_verb_hands_out_a_secret(client, verb, path, body):
    """**One door out** (`_row`), so a route cannot forget. Every response
    goes through it, including the ones that mutate."""
    c, _ = client
    c.put(CH + "/lab", json={"url": WEBHOOK, "key": SECRET})
    c.put(CH + "/other", json={"url": WEBHOOK})
    text = getattr(c, verb)(path, json=body).get_data(as_text=True)
    assert SECRET not in text
    assert "T0/B0" not in text, "an unmasked webhook path escaped"


# --------------------------------------------------------------------- #
#  the listener half — the round trip that needed a terminal              #
# --------------------------------------------------------------------- #

def test_the_listener_reports_absent_before_any_key_exists(client):
    c, _ = client
    got = c.get("/api/notify/listener").get_json()
    assert got["configured"] is False and got["users"] == []


def test_issuing_a_key_returns_it_once_and_never_again(client, tmp_path):
    """A key that is never shown at the moment it is made cannot reach the
    machine it is for. A key readable afterwards is a leak with no purpose.
    Issuing and displaying are different acts (`this-machine.md` § 2)."""
    c, _ = client
    got = c.post("/api/notify/listener/keys/alice").get_json()
    assert got["ok"] is True and got["key"]
    key = got["key"]
    later = c.get("/api/notify/listener")
    assert key not in later.get_data(as_text=True)
    assert later.get_json()["users"] == ["alice"]
    assert later.get_json()["route"] == got["route"]


def test_the_issued_recipe_is_the_file_the_monitor_reads(client):
    """`this-machine.md` § 2, `run-reports.md` § 4.3: the key issued comes
    with the channels file's text to save on the machine that runs the jobs
    -- one recipe, composed where `notify-token` composes its own
    (`auth_setup.notify_recipe`) -- and saved as given, the monitor reads
    the listener's address and key from it.  THE FAILURE IT CATCHES: a key
    answer whose recipe the monitor cannot read."""
    from molbuilder.monitor import read_channels_file
    c, path = client
    got = c.post("/api/notify/listener/keys/alice").get_json()
    recipe = got.get("recipe")
    assert recipe, got
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(recipe)
    channels = read_channels_file().get("channels") or {}
    assert list(channels.values()) == [{"url": got["url"],
                                        "key": got["key"]}], channels


def test_a_second_key_joins_the_route_already_in_the_file(client):
    """A new segment would move the route out from under everybody already
    set up — silently, since a notifier swallows failures. That hazard was
    the duplication, not a step people kept getting wrong."""
    c, _ = client
    first = c.post("/api/notify/listener/keys/alice").get_json()
    second = c.post("/api/notify/listener/keys/bob").get_json()
    assert second["route"] == first["route"]
    assert second["joined"] is True
    assert c.get("/api/notify/listener").get_json()["users"] == ["alice", "bob"]


def test_reissuing_without_replace_is_refused(client):
    """Rotation stops the old key immediately and any job still running with
    it goes silent, so it is never something you do by accident."""
    c, _ = client
    c.post("/api/notify/listener/keys/alice")
    r = c.post("/api/notify/listener/keys/alice")
    assert r.status_code == 400 and "replace" in r.get_json()["error"]
    ok = c.post("/api/notify/listener/keys/alice", json={"replace": True})
    assert ok.status_code == 200


def test_a_user_id_that_could_not_be_a_log_filename_is_refused(client):
    """It becomes a filename in the report log, so it is bounded at the
    moment it is issued rather than at the moment it is written."""
    c, _ = client
    r = c.post("/api/notify/listener/keys/" + "a/b")
    assert r.status_code in (400, 404, 405)


def test_a_route_the_reader_would_refuse_is_refused_at_the_WRITE_door(client):
    """A bad `--route` must not cost the keys that already work.

    `monitor.read_notify_keys` refuses a segment failing its rule by returning
    `(None, {})` -- not the bad route, the WHOLE FILE -- so a route written
    without that check destroys every key already issued and unregisters the
    listener.  Silently, because a notifier swallows failures by design.

    Measured before the fix (2026-09-12): one working key, then
    `issue_notify_key(..., route="a/b")`, and the reader saw no route and ZERO
    keys.  The assertions below are the two halves that matter -- the write is
    refused, AND the file is left exactly as it was.
    """
    from molbuilder.auth_setup import issue_notify_key, NotifyKeyError
    from molbuilder.monitor import read_notify_keys

    c, _dest = client
    assert c.post("/api/notify/listener/keys/alice").get_json()["ok"]
    route_before, keys_before = read_notify_keys()
    assert route_before and "alice" in keys_before

    # `""` is deliberately absent: it is falsy, so it means "not specified"
    # and joins the route already in the file, which is correct.
    for bad in ("a/b", "has space", "x" * 129, "semi;colon", "../etc"):
        with pytest.raises(NotifyKeyError):
            issue_notify_key("bob", route=bad)

    route_after, keys_after = read_notify_keys()
    assert (route_after, keys_after) == (route_before, keys_before), (
        "a refused route changed the file -- alice's key is what this "
        "protects, and the reader returns (None, {}) for the whole file")


def test_the_web_and_the_cli_issue_through_one_door(client, tmp_path):
    """Issue on the tab, then on the command line: the SECOND one joins.

    `run-reports.md` § 4.3 records what two implementations did: each was
    free to generate its own route segment from the same file, so issuing a
    second key moved the route and silenced everyone already set up.  The
    rule is that the segment is a property of the FILE, and whoever issues
    next adopts it.  This runs both issuers against one file and compares
    the answers.
    """
    from click.testing import CliRunner

    from molbuilder.cli import cmd_notify_token
    from molbuilder.monitor import notify_keys_path

    c, _dest = client
    web = c.post("/api/notify/listener/keys/alice").get_json()
    assert web["ok"], web
    keys = notify_keys_path()
    assert keys.exists(), "the web issuer wrote no key file to join"

    # The fixture moves the config directory, which is what keeps this off
    # the real key file.
    out = CliRunner().invoke(cmd_notify_token, ["bob"])
    assert out.exit_code == 0, out.output

    assert f"/api/{web['route']}" in out.output, (
        f"the CLI handed out a different route than the tab did: the tab "
        f"said {web['route']!r} and the CLI printed\n{out.output}\n"
        f"Two segments from one file is the § 4.3 failure -- every key "
        f"issued under the first one stops working, and silently.")
    assert "joined the route already in that file" in out.output, (
        f"the CLI did not recognise an existing route, so it believes it "
        f"is the first issuer here:\n{out.output}")
    # And the tab agrees in the other direction: a second web issue joins too.
    again = c.post("/api/notify/listener/keys/carol").get_json()
    assert again["route"] == web["route"] and again["joined"] is True, again


def test_configured_but_not_live_is_a_state_the_page_can_report(client):
    """The route is registered at startup from the key file, so the FIRST
    key ever issued does not open it until then. A person watching a 404
    deserves to be told, rather than left to guess between the four things a
    404 can mean."""
    c, _ = client
    c.post("/api/notify/listener/keys/alice")
    got = c.get("/api/notify/listener").get_json()
    assert got["configured"] is True
    assert got["live"] is False, "this app started before the file existed"


# --------------------------------------------------------------------- #
#  what a report may carry, for THIS calculation                         #
# --------------------------------------------------------------------- #

def test_the_card_is_offered_exactly_what_a_save_of_that_calculation_accepts(
        client, tmp_path, monkeypatch):
    """`job-request.md` § 3.5: a report field is offered for a calculation only
    when its runs can state it, and a job request naming one they cannot is
    refused at save.  The Task-setup card's offer (this route) and the save
    (the job request's codec) are two doors onto the one declaration, so
    they are asked the same question here -- every field, every calculation
    either engine renders -- and must answer it the same way.  API-level:
    the codec's refusal is the rule under test, and it is reached through
    `job_request.from_dict` exactly as a save reaches it.

    Not vacuous: seconds per iteration is not offered for a PySCF run (the
    timing instrument is the SIESTA wrapper's), nor a step for a transport
    one (its rungs are single points).

    Each kind of a structure is `molbuilder describe`'s, of the road's H2
    (`support.road.described`).  A transport description is stated as the
    save takes it: `describe` cites only a relaxation that finished, which
    an engine run makes, and this file starts none."""
    from molbuilder import job_request
    from molbuilder.report_fields import NAMES
    from molbuilder.task import SCHEMA, Task
    from molbuilder.task import of as task_of
    from support.road import described as describe
    from support.road import read_request, road_tree

    from molbuilder.kind_table import kind
    c, _ = client
    tree = road_tree(tmp_path, monkeypatch)
    # EACH UNDER ITS KIND'S TOPIC, one calculation per engine there.
    calcs = {(engine, calculation): describe(
                 tree, f"P/{kind(calculation).topic}/H2-{engine}",
                 engine=engine, calculation=calculation)
             for engine, calculation in (("siesta", "optimization"),
                                         ("siesta", "vibration"),
                                         ("pyscf", "optimization"),
                                         ("pyscf", "vibration"))}

    def described(engine, calculation, report):
        """A description of ``engine`` and ``calculation``, and the job
        request reporting ``report`` -- read as the save reads both."""
        if calculation == "transport":
            # its identity is the junction it cites (run-identity.md 2.0a),
            # and its stages are its rungs (engines/transport.md § 3.8.2a)
            d = {"schema": SCHEMA, "engine": {"name": engine},
                 "shape": "hierarchical",
                 "run": {"name": "J", "id": "J_p_optimization_relax"},
                 "varies": [], "calculation": calculation,
                 "slots": {"junction": "p/optimization/relax"},
                 # THE SINGLE BIAS, STATED (`engines/transport.md` § 2a.10).
                 "bias": {"voltages_v": [0.0]},
                 "stages": [{"name": n, "overrides": {}}
                            for n in ("seed", "electrode_L", "electrode_R",
                                      "device", "transmission")]}
            task = Task.from_dict(d)
            request = {"schema": job_request.SCHEMA,
                       "stages": {st.name: {"group": i + 1}
                                  for i, st in enumerate(task.stages)}}
        else:
            bundle = calcs[(engine, calculation)]
            task, request = task_of(bundle), read_request(bundle)
        return job_request.from_dict(
            {**request, "notify": {"on_scf_converged": False,
                                   "every_hours": None, "channels": ["*"],
                                   "report": report}}, task)

    offered_somewhere = {}
    for engine, calculation in (("siesta", "optimization"),
                                ("siesta", "vibration"),
                                ("siesta", "transport"),
                                ("pyscf", "optimization"),
                                ("pyscf", "vibration")):
        r = c.get("/api/notify/report-fields",
                  query_string={"engine": engine, "calculation": calculation})
        assert r.status_code == 200, r.data
        offered = [f["name"] for f in r.get_json()["fields"]]
        assert all(f["offered_as"] for f in r.get_json()["fields"])
        for name in NAMES:
            try:
                described(engine, calculation, [name])
                accepted = True
            except ValueError as exc:
                accepted = False
                assert repr(name) in str(exc), str(exc)
            assert accepted == (name in offered), (
                f"{engine} {calculation}: {name!r} is "
                f"{'accepted' if accepted else 'refused'} at save but "
                f"{'offered' if name in offered else 'not offered'} by the "
                f"card")
        offered_somewhere[(engine, calculation)] = set(offered)
    # Both engines' SCF rows are stamped -- the SIESTA tee, a PySCF deck's
    # progress log -- and timed by one rule (2026-09-27).
    assert "per_iter_s" in offered_somewhere[("pyscf", "optimization")]
    assert "geom_step" not in offered_somewhere[("siesta", "transport")]
    assert "max_force" in offered_somewhere[("siesta", "transport")]
    # A RUN OF POINTS' OWN FIELDS are offered for exactly the pairs that run
    # points (`execution/runs-of-points.md`): a SIESTA vibration's phases and
    # a transport calculation's voltages.
    for (engine, calculation), offered in offered_somewhere.items():
        has = (engine, calculation) in {("siesta", "vibration"),
                                        ("siesta", "transport")}
        for name in ("call_elapsed_s", "units_left", "left_at_pace_s"):
            assert (name in offered) == has, (engine, calculation, name)


def test_a_report_field_naming_no_kind_of_the_tables_is_refused_by_name(
        monkeypatch):
    """The kinds and engines a report field names are the tables'
    (`execution/architecture.md` § 3.3): checked where a field is asked on
    this machine, a stray name refused naming the field.

    THE SILENT FAILURE: a field naming a kind the table renamed, offered
    for no calculation and never said."""
    import dataclasses
    from molbuilder import report_fields as R
    from molbuilder.kind_table import KindTableError
    stray = dataclasses.replace(R.FIELDS[0], calculations=("no_such_kind",))
    monkeypatch.setattr(R, "FIELDS", (*R.FIELDS, stray))
    monkeypatch.setattr(R, "_CHECKED", False)
    with pytest.raises(KindTableError) as got:
        R.for_run("siesta", "optimization")
    assert stray.name in str(got.value) and "no_such_kind" in str(got.value)


# --------------------------------------------------------------------- #
#  what the listener received, read back (this-machine.md 4.1)          #
# --------------------------------------------------------------------- #

def test_the_reports_the_listener_received_are_read_back_as_the_card(client):
    """`this-machine.md` § 4.1, `web-api.md`: the reports route reads the
    listener's files, newest first, each with the chat card's picture;
    `since` narrows; a line whose sent time is no number does not read,
    skipped and counted.  Silent failure otherwise: a tab drawing a card the
    chats never got, or -- from one report whose sender put text as its
    time (the listener keeps it) -- every report hidden behind an answer of
    500 (F12's review, P-D3)."""
    import time

    from molbuilder.web.blueprints import notify as N
    from molbuilder.web.blueprints.notify import SCHEMA, _logger_for
    N._loggers.clear()            # rotating handlers are cached per user
    c, _path = client
    now = time.time()
    for i, (event, energy) in enumerate((("start", None),
                                         ("scf_converged", -1211221.06))):
        record = {"run": "fine_optimization_01_fine", "job": "62238108",
                  "host": "scc010", "sent_at": now - 100 + i, "event": event,
                  "text": f"running | step {i}", "state": "running",
                  "v": SCHEMA, "user": "alice", "received_at": now}
        if energy is not None:
            record["energy"] = energy
        _logger_for("alice").info(json.dumps(record))
    _logger_for("alice").info(json.dumps({**record, "sent_at": "x"}))
    d = c.get("/api/notify/reports").get_json()
    assert d["ok"] and d["total"] == 2 and d["skipped"] == 1, d
    first = d["reports"][0]
    assert first["event"] == "scf_converged"                # newest first
    assert first["card"]["title"] == "fine_optimization_01_fine · 62238108 — running"
    assert ("energy", "-1211221.06 eV") in [tuple(f) for f in first["card"]["fields"]]
    d = c.get(f"/api/notify/reports?since={now - 100 + 0.5}").get_json()
    assert [r["event"] for r in d["reports"]] == ["scf_converged"]


def test_the_tab_lists_every_report_whoever_s_key_sent_it(tmp_path,
                                                          monkeypatch):
    """`this-machine.md` § 4.1: the tab lists every report the listener
    received -- a key issued to a short name, a key issued to the signed-in
    email -- newest first, its filter the one narrowing.  THE SILENT FAILURE
    (the user, 2026-12-05: "since you already have the filter, why ... filter
    before the filter"): 255 reports kept under the key's short name, and
    the tab, asking for the signed-in email, listing none."""
    import time

    from molbuilder import auth_setup
    from molbuilder.web.blueprints import notify as N
    from molbuilder.web.blueprints.notify import SCHEMA, _logger_for
    N._loggers.clear()            # rotating handlers are cached per user
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    app = create_app(config={
        "rate_limit": {"enabled": False},
        "auth": auth_setup.build_auth_block(
            [auth_setup.build_asu_cas_entry("alice")])})
    c = app.test_client()
    now = time.time()
    for n, user in enumerate(("alice", "alice@asu.edu")):
        _logger_for(user).info(json.dumps({
            "run": f"run_{n}", "job": "62238108", "host": "scc010",
            "sent_at": now - 10 + n, "event": "start",
            "text": "running | step 0", "state": "running", "v": SCHEMA,
            "user": user, "received_at": now}))
    with c.session_transaction() as s:
        s["user"] = {"email": "alice@asu.edu", "name": "alice@asu.edu"}
    r = c.get("/api/notify/reports")
    assert r.status_code == 200, r.get_data(as_text=True)[:300]
    d = r.get_json()
    assert d["ok"] and d["total"] == 2, d
    assert [(x["run"], x["user"]) for x in d["reports"]] == [
        ("run_1", "alice@asu.edu"), ("run_0", "alice")], d


def test_every_report_is_sent_none_held_back_by_count(client):
    """`this-machine.md` § 4.1: the tab is sent every report the listener
    received, so its filter reaches the oldest -- 256 on the user's server,
    where the newest 200 left 56 no filter could find (the user,
    2026-12-05: "Send all")."""
    import time

    from molbuilder.web.blueprints import notify as N
    from molbuilder.web.blueprints.notify import SCHEMA, _logger_for
    N._loggers.clear()            # rotating handlers are cached per user
    c, _path = client
    now = time.time()
    for i in range(256):
        _logger_for("alice").info(json.dumps({
            "run": f"run_{i:03d}", "job": "62238108", "host": "scc010",
            "sent_at": now - 1000 + i, "event": "periodic",
            "text": "running", "state": "running", "v": SCHEMA,
            "user": "alice", "received_at": now}))
    d = c.get("/api/notify/reports").get_json()
    assert d["total"] == 256 and len(d["reports"]) == 256, (
        d["total"], len(d["reports"]))
    assert d["reports"][-1]["run"] == "run_000", d["reports"][-1]["run"]


def test_the_older_reports_rotated_aside_are_listed_too(client):
    """`this-machine.md` § 4.1, `run-reports.md` § 4.1a: a person's file
    rotates at 1 MB, the older reports moved beside it as
    ``<user>.jsonl.1``; the tab lists them too, newest first across the
    files (the user, 2026-12-05: "Read them too")."""
    import time

    from molbuilder.web.blueprints.notify import SCHEMA, reports_path
    c, _path = client
    now = time.time()
    current = reports_path("alice")
    current.parent.mkdir(parents=True, exist_ok=True)

    def line(run, sent_at):
        return json.dumps({"run": run, "job": "62238108", "host": "scc010",
                           "sent_at": sent_at, "event": "periodic",
                           "text": "running", "state": "running",
                           "v": SCHEMA, "user": "alice",
                           "received_at": now}) + "\n"
    current.write_text(line("newer", now))
    current.with_name(current.name + ".1").write_text(line("older", now - 60))
    d = c.get("/api/notify/reports").get_json()
    assert [r["run"] for r in d["reports"]] == ["newer", "older"], d


# --------------------------------------------------------------------- #
#  the clean-up, an admin's (this-machine.md 4.2)                        #
# --------------------------------------------------------------------- #

def _clean_app(monkeypatch, tmp_path, admins):
    """An app whose admin list is ``admins`` (empty: anyone signed in), a
    session's signing key supplied as the admin tests do."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    app = create_app(config={"rate_limit": {"enabled": False},
                             "admin": {"emails": admins}})
    app.secret_key = "test-only-not-a-real-key"
    return app.test_client()


def _signed_in(c, email):
    with c.session_transaction() as s:
        s["user"] = {"email": email}
    return c


def _report(run, sent_at, user="alice"):
    from molbuilder.web.blueprints.notify import SCHEMA
    return json.dumps({"run": run, "job": "62238108", "host": "scc010",
                       "sent_at": sent_at, "event": "periodic",
                       "text": "running", "state": "running", "v": SCHEMA,
                       "user": user, "received_at": sent_at}) + "\n"


def test_an_admin_removes_the_reports_older_than_the_days_given(
        tmp_path, monkeypatch):
    """THE FAILURES IT CATCHES: a clean-up that removes a newer report, a
    line it cannot date, or a report arriving after it -- or a first click
    that removes anything.  `this-machine.md` § 4.2 (the user, 2026-12-05:
    "a clean up button to remove old record"): the first ask counts and
    writes nothing; the second removes the reports sent more than ``days``
    ago from every person's file and the rotated ones, keeps the newer ones
    and a line that does not read, and deletes a rotated file left with
    nothing; a report arriving after lands in the file as before."""
    import time

    from molbuilder.web.blueprints import notify as N
    N._loggers.clear()            # rotating handlers are cached per user
    c = _signed_in(_clean_app(monkeypatch, tmp_path, []), "alice@asu.edu")
    day, now = 86400, time.time()
    N._logger_for("alice").info(_report("new_alice", now - 1 * day).strip())
    alice = N.reports_path("alice")
    with open(alice, "a") as fh:
        fh.write(_report("old_alice", now - 40 * day))
        fh.write("not a report\n")
    alice.with_name(alice.name + ".1").write_text(
        _report("older_alice", now - 90 * day))
    N.reports_path("bob").write_text(_report("old_bob", now - 31 * day)
                                     + _report("new_bob", now - 2 * day))
    assert c.get("/api/notify/reports").get_json().get("can_clean") is True
    r = c.post("/api/notify/reports/clean", json={"days": 30, "dry": True})
    assert r.status_code == 200 and r.get_json()["count"] == 3, r.get_json()
    assert c.get("/api/notify/reports").get_json()["total"] == 5
    r = c.post("/api/notify/reports/clean", json={"days": 30})
    assert r.status_code == 200 and r.get_json()["removed"] == 3, r.get_json()
    runs = [x["run"] for x in c.get("/api/notify/reports").get_json()["reports"]]
    assert runs == ["new_alice", "new_bob"], runs
    assert "not a report" in alice.read_text()
    assert not alice.with_name(alice.name + ".1").exists()
    N._logger_for("alice").info(_report("after", now).strip())
    runs = [x["run"] for x in c.get("/api/notify/reports").get_json()["reports"]]
    assert runs == ["after", "new_alice", "new_bob"], runs


def test_only_an_admin_may_clean_up(tmp_path, monkeypatch):
    """THE FAILURE IT CATCHES: a signed-in person the admin list leaves
    out, or nobody signed in, removing everyone's reports.
    `this-machine.md` § 4.2, `access-control.md` § 5: both are refused with
    the one 403 and told no button; nothing is removed.  ``days`` a whole
    number, 0 or more."""
    import time

    from molbuilder.web.blueprints import notify as N
    from molbuilder.web.admin import NOT_AN_ADMIN
    N._loggers.clear()
    c = _clean_app(monkeypatch, tmp_path, ["boss@example.org"])
    N.reports_path("alice").parent.mkdir(parents=True, exist_ok=True)
    N.reports_path("alice").write_text(_report("old", time.time() - 99 * 86400))
    for who in (None, "alice@asu.edu"):
        if who:
            _signed_in(c, who)
        assert c.get("/api/notify/reports").get_json().get("can_clean") is False
        r = c.post("/api/notify/reports/clean", json={"days": 30})
        assert r.status_code == 403 and r.get_json()["error"] == NOT_AN_ADMIN
    assert c.get("/api/notify/reports").get_json()["total"] == 1
    _signed_in(c, "boss@example.org")
    for bad in (-1, 1.5, "30", True, None):
        r = c.post("/api/notify/reports/clean", json={"days": bad})
        assert r.status_code == 400, (bad, r.get_json())


def test_a_person_whose_every_report_is_old_still_receives_the_next(
        tmp_path, monkeypatch):
    """THE FAILURE IT CATCHES: a person whose every report was older than
    the days -- a colleague quiet for 40 days -- has their own file deleted
    while the listener holds it open, and every later report of theirs
    goes into a deleted file the tab never lists.  `this-machine.md` § 4.2:
    a person's own file is emptied and kept."""
    import time

    from molbuilder.web.blueprints import notify as N
    N._loggers.clear()            # rotating handlers are cached per user
    c = _signed_in(_clean_app(monkeypatch, tmp_path, []), "alice@asu.edu")
    now = time.time()
    N._logger_for("bob").info(_report("old_bob", now - 40 * 86400,
                                      user="bob").strip())
    r = c.post("/api/notify/reports/clean", json={"days": 30})
    assert r.get_json()["removed"] == 1, r.get_json()
    N._logger_for("bob").info(_report("new_bob", now, user="bob").strip())
    runs = [x["run"] for x in c.get("/api/notify/reports").get_json()["reports"]]
    assert runs == ["new_bob"], runs


def test_zero_days_removes_every_report(tmp_path, monkeypatch):
    """THE FAILURE IT CATCHES: 0 days refused, or keeping the reports of the
    last day.  `this-machine.md` § 4.2: 0 removes every report."""
    import time

    from molbuilder.web.blueprints import notify as N
    N._loggers.clear()
    c = _signed_in(_clean_app(monkeypatch, tmp_path, []), "alice@asu.edu")
    now = time.time()
    N.reports_path("alice").parent.mkdir(parents=True, exist_ok=True)
    N.reports_path("alice").write_text(_report("a", now - 3600)
                                       + _report("b", now - 60))
    r = c.post("/api/notify/reports/clean", json={"days": 0})
    assert r.status_code == 200 and r.get_json()["removed"] == 2, r.get_json()
    assert c.get("/api/notify/reports").get_json()["total"] == 0
