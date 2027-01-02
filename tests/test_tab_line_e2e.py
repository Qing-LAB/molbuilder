"""The tab line, as it is drawn (`web/tabs.md` § 1): two tones, one meaning
each -- a group, the head and the page's group in the menu, in the group's
tone; the page open, on the ribbon and in the menu, in the selection's blue.
"""
from __future__ import annotations

import colorsys
import re

import pytest

pytestmark = pytest.mark.e2e


from support.sidebar import WAIT_MS  # noqa: E402
from support.tooling import expect  # noqa: E402

#: Two tones are a hue apart by at least this, in degrees: the group's on the
#: far side of the colour wheel from the blue (`web/tabs.md` § 1), so two
#: shades of one hue are one tone.
_TONES_APART_DEG = 90.0


def _rgb(css: str) -> str:
    """The first ``rgb(...)`` of a computed colour or a gradient."""
    return re.search(r"rgb\([^)]*\)", css).group(0)


def _two_tones(one: str, other: str) -> bool:
    """Whether two computed colours are two tones: each a colour, not a
    grey, and their hues at least `_TONES_APART_DEG` apart."""
    hls = [colorsys.rgb_to_hls(*(int(v) / 255 for v in
                                 re.findall(r"\d+", _rgb(c))[:3]))
           for c in (one, other)]
    if any(saturation == 0 for _hue, _light, saturation in hls):
        return False
    apart = abs(hls[0][0] - hls[1][0]) * 360.0
    return min(apart, 360.0 - apart) >= _TONES_APART_DEG


def test_a_group_and_the_page_open_are_drawn_in_two_tones(page, app_per_test):
    """On Molbuilder the line reads *Science ▶ Molbuilder*: the group and the
    page open are two tones, on the line and in the menu alike, the group the
    same tone in both places, so the group and the page never read as one
    (the person, 2026-12-29: "the color tone of sciences etc should be
    different from the subitems. currently both are blue and this looks
    confusing").

    JupyterLab's entry, set apart at the line's end, wears the group's tone
    (the person: "jupyter notebook button can share that color to so it
    stands out").

    MUTATIONS THIS MUST FAIL AGAINST: the head and the page open in one
    tone -- two shades of one blue, as before, or the group in grey;
    JupyterLab's entry not in the group's tone; the page's group and the
    page in one tone in the menu; the group drawn in one tone on the line and
    another in the menu."""
    page.goto(f"{app_per_test}/molbuilder")
    head = page.locator("nav.app-tabs .app-tabs__head")
    head.wait_for(timeout=WAIT_MS)
    ground = "(e) => getComputedStyle(e).backgroundImage"
    head_ground = head.evaluate(ground)
    on_line = page.locator("nav.app-tabs .app-tabs__ribbon .app-tab.is-active")
    assert _two_tones(head_ground, on_line.evaluate(ground)), (
        "the group and the page open share one tone on the line")
    aside = page.locator("nav.app-tabs .app-tab--aside")
    assert aside.evaluate("(e) => getComputedStyle(e).backgroundColor") == (
        _rgb(head_ground)), (
        "JupyterLab's entry, set apart, is not in the group's tone")

    head.click()
    colour = "(e) => getComputedStyle(e).backgroundColor"
    group = page.locator("nav.app-tabs .app-tabs__menu button.is-active")
    group.hover()
    tab = page.locator("nav.app-tabs .app-tabs__group-tabs a.is-active")
    expect(tab).to_be_visible(timeout=WAIT_MS)
    assert _two_tones(group.evaluate(colour), tab.evaluate(colour)), (
        "the group and the page open share one tone in the menu")
    assert group.evaluate(colour) == _rgb(head_ground), (
        "the group is drawn in one tone on the line and another in the menu")
