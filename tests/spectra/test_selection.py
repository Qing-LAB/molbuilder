"""``select_modes``: which modes the per-mode probe runs on.

`engines/vibration.md` § 4.8 -- the three selectors and the frequency window
that filters `all`.  The PySCF vibration script imports this function from
`mb_pyscf.pyz` (`engines/pyscf.md` § 3), so these test the selector a run
uses.  The listed modes' TEXT is read by
`PySCFConfig.explicit_modes` before it gets here, and is tested where it is
read (`test_methods.py`, the end-to-end probe run).
"""

from __future__ import annotations

from molbuilder.spectra.selection import select_modes

#: Six modes' frequencies, cm⁻¹, in mode order.
FREQS = [412.3, 745.0, 1023.4, 1612.0, 2956.0, 3656.0]


def test_skip_selects_nothing():
    assert select_modes(FREQS, "skip") == []


def test_all_selects_every_mode_inside_the_window():
    """Window [800, 2500] -> modes 3 (1023) and 4 (1612)."""
    assert select_modes(FREQS, "all") == [1, 2, 3, 4, 5, 6]
    assert select_modes(FREQS, "all", freq_min_cm1=800.0,
                        freq_max_cm1=2500.0) == [3, 4]


def test_explicit_selects_the_listed_modes_and_ignores_the_window():
    """Naming a mode is saying *that one*: the window, which would drop
    mode 3, does not apply.  A number that names no mode -- 9, of six -- is
    dropped (§ 4.8): nothing can be probed for it."""
    assert select_modes(FREQS, "explicit", explicit=[3, 5, 6],
                        freq_min_cm1=2000.0) == [3, 5, 6]
    assert select_modes(FREQS, "explicit", explicit=[3, 9]) == [3]


# ---------------------------------------------------------------------------
# THE ORDER A STAGE'S RAMAN POINTS RUN IN (`engines/vibration.md` § 5.12,
# item 4): the unfinished mode weighing most runs next; a mode not listed
# weighs 0, so with no weights the order is the listing's -- the equilibrium,
# then the modes from low to high frequency.
# ---------------------------------------------------------------------------

#: A run's optical calls still to run, in its listing order: the
#: equilibrium, then each mode's two sides.
_STILL = [("f000", None), ("f001", 1), ("f002", 1), ("f003", 2), ("f004", 2),
          ("f005", 3), ("f006", 3)]


def test_with_no_weights_the_calls_run_in_the_listing_order():
    from molbuilder.spectra.selection import next_optical
    order, still = [], list(_STILL)
    while still:
        name = next_optical(still, {})
        order.append(name)
        still = [p for p in still if p[0] != name]
    assert order == ["f000", "f001", "f002", "f003", "f004", "f005", "f006"]


def test_the_heaviest_unfinished_mode_runs_next_its_two_sides_together():
    """The person's example (2026-12-06): every mode at 0; a 1 beside one
    mode puts it before the rest; a 2 beside another, put before the first
    one started, puts that one first -- only the unfinished compared."""
    from molbuilder.spectra.selection import next_optical
    weights = {3: 1}
    assert next_optical(_STILL, weights) == "f005"
    weights = {3: 1, 2: 2}
    assert next_optical(_STILL, weights) == "f003"
    # mode 2's first side ran: its second follows before mode 3.
    still = [p for p in _STILL if p[0] != "f003"]
    assert next_optical(still, weights) == "f004"
    # a negative weight puts a mode after the unweighted ones.
    assert next_optical(_STILL, {0: -1}) == "f001"
    assert next_optical([], weights) is None


def test_the_order_file_reads_a_mode_and_a_weight_a_line_and_says_the_rest():
    from molbuilder.spectra.selection import read_order
    weights, skipped = read_order(
        "# mode  weight\n"
        "12  5\n"
        "7   3   # the C-S stretch\n"
        "0   1.5\n"
        "7   4\n"
        "\n"
        "twelve 5\n"
        "3\n"
        "-1 2\n"
        "4 nan\n")
    assert weights == {12: 5.0, 7: 4.0, 0: 1.5}
    assert skipped == ["twelve 5", "3", "-1 2", "4 nan"]
