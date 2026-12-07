"""End-to-end contract: a host whose GPU driver is unreachable says so
in the browser, even before the user opens the load card.

Why this file exists
====================

``/api/system/load`` returns an empty ``gpus`` list for two causes that
are opposite news -- "this box has no GPU" and "this box has a GPU and
the driver is broken" -- and for a long time the widget rendered both
the same way: a tidy two-cell strip.  On 2026-08-04 that cost real
time.  A driver upgrade on the development host left the userspace
library (595.84) ahead of the loaded kernel module (595.71.05);
``nvidia-smi`` had been dead for five weeks; the monitor showed no GPU
cells and looked completely normal.

Two things now carry the reason, and BOTH are exercised here because
the interesting one is easy to get wrong:

  * the notice under the strip -- for a user with the card open;
  * the marker on the header pill -- for a user with the card CLOSED,
    which is every user on their first visit (the card is collapsed by
    default, and collapsing stops polling).  A fault that is only
    visible inside a folded-away card is a fault nobody sees.

The rule is `web/results.md` § 6.3.  The server runs in-process here: the
broken driver is an ``nvidia-smi`` first on PATH that fails as the measured
one did (`support.machines.a_gpu_tool`, ``DRIVER_MISMATCH``), and a CPU-only
box one with none on its PATH (`support.machines.no_gpu_tool`) -- the real
sampler asks, composes its answer and hands it to the page.  Nothing about
the front-end path is stubbed.
"""
from __future__ import annotations


import pytest


#: The reason the sampler composes for the driver/library mismatch measured
#: on the development host (2026-09-18: `nvidia-smi` exits 18 and says why on
#: stdout, `support.machines.DRIVER_MISMATCH`;
#: `web/blueprints/system_load._gpu_snapshot`).
_REASON = ("nvidia-smi exited 18: "
           "Failed to initialize NVML: Driver/library version mismatch")


@pytest.fixture(scope="module")
def flask_server(isolated_projects_root_module):
    from support.live_server import serve
    with serve() as base_url:
        yield base_url


def _open_results(page, base_url):
    """Load /results and wait until the load reading has come back;
    return the reading the server sent.

    Waiting on the response (rather than a timeout) is what makes the
    negative test below deterministic: by the time it returns, the
    widget has been told what the GPU situation is.
    """
    with page.expect_response(lambda r: "/api/system/load" in r.url) as sent:
        page.goto(f"{base_url}/results")
    page.wait_for_selector("#system-load-monitor", timeout=5000)
    return sent.value.json()["data"]


def _a_broken_driver(tmp_path, monkeypatch):
    """The server's host in the broken-driver state: an ``nvidia-smi``
    first on PATH that fails as the measured one did -- the reason on
    stdout, exit 18 (`support.machines.a_gpu_tool`) -- which the server's
    own sampler asks."""
    from support.machines import DRIVER_MISMATCH, a_gpu_tool
    a_gpu_tool(tmp_path, monkeypatch, DRIVER_MISMATCH)


class TestABrokenDriverIsVisible:

    def test_the_pill_is_marked_while_the_card_is_still_collapsed(
            self, page, flask_server, tmp_path, monkeypatch):
        """The first visit shows a collapsed card, so the pill is the
        only thing on screen -- and it has to carry the news: marked, its
        hover giving the reason (`web/results.md` § 6.3, *You do not have to
        open the card to find out*)."""
        _a_broken_driver(tmp_path, monkeypatch)
        _open_results(page, flask_server)

        # Precondition: this really is the collapsed, non-polling state.
        # If the card ever stops defaulting to collapsed, this test is
        # no longer testing the case it was written for.
        assert page.locator("#system-load-monitor.is-collapsed").count() == 1, \
            "card is not collapsed on first visit; the premise changed"

        pill = page.locator(".system-load-toggle")
        page.wait_for_selector(".system-load-toggle.has-gpu-fault",
                               timeout=5000)
        # The reason is reachable without expanding anything.
        assert _REASON in pill.get_attribute("title")
        # ...and the notice is NOT what delivered it -- it is inside the
        # folded card.
        assert page.locator(".system-load-notice").is_visible() is False

    def test_opening_the_card_gives_the_reason_in_full(
            self, page, flask_server, tmp_path, monkeypatch):
        """Open the card and the notice states the failure, and that it
        clears by itself once the host is fixed: the server asks the driver
        again every few seconds, nothing needs restarting
        (`web/results.md` § 6.3).

        THE SILENT FAILURE: the notice telling the person to restart a
        server that asks again within seconds (corrected 2026-11-02)."""
        _a_broken_driver(tmp_path, monkeypatch)
        _open_results(page, flask_server)
        page.wait_for_selector(".system-load-toggle.has-gpu-fault",
                               timeout=5000)

        page.locator(".system-load-toggle").click()

        notice = page.locator(".system-load-notice")
        notice.wait_for(state="visible", timeout=5000)
        text = notice.inner_text()
        assert _REASON in text
        assert "asks the driver again every few seconds" in text, text
        assert "clears by itself" in text, text
        # The GPU cells stay hidden -- there are no numbers to draw.
        for metric in ("gpu", "gpubw", "vram"):
            assert page.locator(
                f".system-load-cell[data-metric='{metric}']"
            ).is_visible() is False, f"{metric} cell drawn without data"


class TestAHealthyHostSaysNothing:

    def test_no_marker_and_no_notice_when_there_is_no_fault(
            self, page, flask_server, monkeypatch):
        """A CPU-only box is not a fault.  Nothing is marked, nothing is
        printed -- otherwise the warning becomes background noise and
        stops meaning anything (`web/results.md` § 6.3: *Only the second
        case prints anything*): the server's host with no GPU tool on its
        PATH (`support.machines.no_gpu_tool`), so what it sends is no GPU
        and no reason.

        THE SILENT FAILURE: the page taking an empty list for a fault --
        every CPU-only box marked."""
        from support.machines import no_gpu_tool
        no_gpu_tool(monkeypatch)
        sent = _open_results(page, flask_server)
        # Precondition: the server sent the CPU-only answer -- a host GPU
        # tool still found would leave this test reading another case.
        assert (sent["gpus"], sent["gpu_error"]) == ([], None), sent

        # Expand and wait for a rendered sample, so the assertions below
        # are made against a widget that has demonstrably processed a
        # reading rather than one that simply hasn't got there yet.
        page.locator(".system-load-toggle").click()
        page.wait_for_function(
            """() => {
                const v = document.querySelector(
                    "[data-metric='cpu'] [data-value]");
                return v && v.textContent.trim() !== "\\u2014";
            }""",
            timeout=10000,
        )

        assert page.locator(".system-load-toggle.has-gpu-fault").count() == 0
        assert page.locator(".system-load-notice").is_visible() is False


#: THE CPU SPARKLINE'S LINE: the colour most of its line's pixels carry --
#: a 1.5 px line is never fully opaque at every height, so a pixel counts at
#: alpha 100 and above, the fill beneath it (18 %, about 46) left out -- and the palette's three band colours (`--ok`, `--warn`, `--bad`,
#: `lib/tokens.css`) as the page computes them.
_SPARK = """() => {
    const c = document.querySelector("[data-metric='cpu'] canvas.spark");
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    const seen = new Map();
    for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] < 100) continue;
        const k = `rgb(${d[i]}, ${d[i + 1]}, ${d[i + 2]})`;
        seen.set(k, (seen.get(k) || 0) + 1);
    }
    const line = [...seen].sort((a, b) => b[1] - a[1])[0];
    const probe = document.createElement('span');
    document.body.appendChild(probe);
    const band = {};
    for (const t of ['--ok', '--warn', '--bad']) {
        probe.style.color = `var(${t})`;
        band[t] = getComputedStyle(probe).color;
    }
    probe.remove();
    return { line: line ? line[0] : null, band };
}"""


def test_the_sparkline_draws_in_the_palettes_band_colours(
        page, flask_server, monkeypatch):
    """`web/results.md` § 6: open, the card keeps its readings as a
    sparkline behind each number, its line coloured by the current value --
    green, amber, red -- the palette's band colours (`ui-contract.md` § 2,
    one palette file).  A GUARD.

    THE SILENT FAILURE: a band colour the page does not define -- a token
    renamed in `lib/tokens.css`, the monitor's sheet not loaded -- draws no
    line at all, every number still shown beside an empty strip."""
    from support.machines import no_gpu_tool
    no_gpu_tool(monkeypatch)
    errors: list = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    _open_results(page, flask_server)
    page.locator(".system-load-toggle").click()
    # Two readings at least: a line needs two points.  A line never drawn is
    # the failure itself: the wait ends, and the checks below say it.
    from playwright.sync_api import TimeoutError as NoLineYet
    try:
        page.wait_for_function(
            """() => {
                const c = document.querySelector(
                    "[data-metric='cpu'] canvas.spark");
                if (!c) return false;
                const d = c.getContext('2d').getImageData(
                    0, 0, c.width, c.height).data;
                for (let i = 3; i < d.length; i += 4) {
                    if (d[i] >= 100) return true;
                }
                return false;
            }""",
            timeout=15000,
        )
    except NoLineYet:
        pass
    drawn = page.evaluate(_SPARK)
    assert errors == [], errors
    assert drawn["line"] is not None, f"no sparkline drawn: {drawn}"

    def rgb(text):
        return [int(x) for x in text[text.index("(") + 1:-1].split(",")[:3]]
    # THE CANVAS ROUNDS a colour as it paints it: a few units off its token.
    off = min(max(abs(a - b) for a, b in zip(rgb(drawn["line"]), rgb(band)))
              for band in drawn["band"].values())
    assert off <= 6, drawn
