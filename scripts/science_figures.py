"""THE FIGURES OF THE FOUR VIBRATION SCIENCE CHAPTERS --
`docs/science/vibrational-averaging.md`, `docs/science/normal-modes.md`,
`docs/science/vibrational-optical-response.md` and
`docs/science/relaxation-to-spectrum.md`.

Each figure is drawn one of three ways, and its function says which:

- from the science's closed forms, with numpy and scipy (the Hermite
  functions, Mehler's sum, the one-quantum distribution function, the lists
  the events make, the Gauss-Hermite nodes, two Morse curves drawn as a
  schematic, a thermal spread's sensitivity to its frequency) --
  molbuilder's own numbers are not used, but for the one figure that sets
  molbuilder's draws (a state's distribution's ``draw``:
  `distribution.of_state`, `oscillator.Oscillator`,
  `oscillator_state.level` and ``thermal``, `sampling.normal_stream`)
  beside the density they must follow, and the spread's sensitivity, its
  closed form checked against molbuilder's oscillator
  (`oscillator.thermal_spread_amu12_ang`) before it is drawn;
- from the two runs molbuilder carries (`molbuilder/data/examples/
  vibration-frames-run/`: the PySCF methanol and the SIESTA CO2), copied
  into a temporary folder and read through `molbuilder.postprocess` as a
  person's script reads them, so a figure's numbers are the ones the
  chapters print -- beside it, three names of molbuilder's own the
  Raman figures draw by: `vibration.largest_move`, a push's
  most-moving atom, and the activity rule's default share and Raman band
  floor (`spectra.activity.DEFAULT_ACTIVITY_SHARE`,
  ``CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU``).  One number is typed: the
  carried CO2's band strength at the force-constant step, from the
  same calculation made under the other step rule by
  `tests/test_siesta_raman_step_e2e.py`, not carried
  (:data:`_CO2_STRETCH_AT_FC_STEP_A4_AMU`);
- from a person's run that is not carried, its numbers typed
  (:data:`_JUNCTION_CUTS`): a gold-BDT-gold junction's equilibrium optical
  call, its pairs counted from its ``.EIG`` by SIESTA's own rule and its
  polarizability at each cutoff read from its ``.EPSIMG`` through
  molbuilder's own integral (`spectra.raman.eps1_minus_one`,
  `polarizability_a3`).

Run from the repository root with the molbuilder env's Python:

    "${CONDA_PREFIX:?}/bin/python" scripts/science_figures.py [IMG_ROOT]

It writes `docs/img/<chapter>/*.svg` (or under IMG_ROOT when given), each
white-backed so it reads on the Documents tab's light and dark pages alike.
"""
from __future__ import annotations

import functools
import math
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import special, stats  # noqa: E402

_ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(_ARGS[0]) if _ARGS else Path("docs/img")
VA, NM, VOR, RS = ("vibrational-averaging", "normal-modes",
                   "vibrational-optical-response",
                   "relaxation-to-spectrum")        # each chapter's folder

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "legend.fontsize": 8.5, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none",
    # THE SAME FILE FROM THE SAME FIGURE: a fixed salt for the SVG's ids and
    # no date (`save`), so drawing again changes only what changed.
    "svg.hashsalt": "molbuilder-science-figures",
})
INK = "#1f2933"
C = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2",
     "#be185d"]


def psi2(n: int, x):
    """|psi_n|^2 in x = Q / Q_zp (unit spread at n = 0): the Hermite
    function's square, H_n(xi)^2 e^-xi^2 / (2^n n! sqrt(pi)), xi = x/sqrt2,
    times dxi/dx = 1/sqrt2."""
    xi = np.asarray(x, dtype=float) / math.sqrt(2.0)
    h = special.eval_hermite(n, xi)
    return h * h * np.exp(-xi * xi) / (
        2.0 ** n * math.factorial(n) * math.sqrt(math.pi)) / math.sqrt(2.0)


def gauss(x, s):
    return np.exp(-0.5 * (x / s) ** 2) / (math.sqrt(2.0 * math.pi) * s)


def thermal_p(n: int, nbar: float) -> float:
    return nbar ** n / (nbar + 1.0) ** (n + 1)


def photon_added(x, nbar: float, nmax: int = 60):
    """One quantum added to a thermal state of nbar: p'_n = n nbar^(n-1) /
    (nbar+1)^(n+1)."""
    out = np.zeros_like(np.asarray(x, dtype=float))
    for n in range(1, nmax):
        out += n * nbar ** (n - 1) / (nbar + 1.0) ** (n + 1) * psi2(n, x)
    return out


def F1(x):
    """The one-quantum distribution function in x: Phi(x) - x phi(x)."""
    x = np.asarray(x, dtype=float)
    return stats.norm.cdf(x) - x * stats.norm.pdf(x)


def F1_inverse(u):
    from scipy import optimize
    return np.array([optimize.brentq(lambda x: F1(x) - v, -12, 12)
                     for v in np.atleast_1d(u)])


def save(fig, name, chapter=VA):
    folder = OUT / chapter
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name, format="svg", bbox_inches="tight", dpi=150,
                metadata={"Date": None})
    if "--png" in sys.argv:                  # a look at it, for its author
        fig.savefig(folder / name.replace(".svg", ".png"), dpi=110,
                    bbox_inches="tight")
    plt.close(fig)


@functools.lru_cache(maxsize=None)
def _tree() -> Path:
    """One temporary folder for the script's run, removed when it ends."""
    holder = tempfile.TemporaryDirectory(prefix="science-figures-")
    _tree.holder = holder                    # kept alive until the exit
    return Path(holder.name)


@functools.lru_cache(maxsize=None)
def carried_run(name: str) -> Path:
    """The carried calculation `name` ("methanol" or "CO2") copied into a
    temporary folder, the way a person's script reads it; the run folder of
    its vibration returned. The package's own copy is never opened for
    writing."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from molbuilder import data_dir
    dst = _tree() / "P" / "spectrum" / name
    shutil.copytree(data_dir() / "examples" / "vibration-frames-run" / name,
                    dst)
    return dst / "01_freq" / "run-0"


# ---------------------------------------------------------------------- #
def fig_states():
    x = np.linspace(-6, 6, 1201)
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(x, gauss(x, 1.0), color=C[0], lw=2,
            label=r"thermal at 0 K: ground state, $\sigma = Q_{\rm zp}$")
    ax.plot(x, gauss(x, math.sqrt(3.0)), color=C[0], lw=1.6, ls="--",
            label=r"thermal, $\bar n = 1$: $\sigma = \sqrt{3}\,Q_{\rm zp}$")
    ax.plot(x, psi2(1, x), color=C[1], lw=2,
            label=r"one quantum: $|\psi_1|^2$ (one photon, cold mode)")
    ax.plot(x, photon_added(x, 1.0), color=C[3], lw=1.6, ls="-.",
            label=r"one photon on a warm mode ($\bar n = 1$): photon-added thermal")
    ax.set_xlabel(r"$Q\,/\,Q_{\rm zp}$")
    ax.set_ylabel(r"$P(Q)\;\times Q_{\rm zp}$")
    ax.set_title("Where one mode sits, in each state")
    # THE LEGEND BESIDE THE AXES, never over the curves it names.
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    ax.set_xlim(-6, 6)
    ax.set_ylim(0, 0.42)
    save(fig, "states-of-one-mode.svg")


def fig_mehler():
    x = np.linspace(-6, 6, 301)
    nbar = 1.0
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    total = np.zeros_like(x)
    for n in range(0, 7):
        part = thermal_p(n, nbar) * psi2(n, x)
        ax.fill_between(x, total, total + part, color=C[n % len(C)],
                        alpha=0.35, lw=0,
                        label=fr"$p_{n}\,|\psi_{n}|^2$, $p_{n}="
                              fr"{Fraction(thermal_p(n, nbar)).limit_denominator(4096)}$")
        total = total + part
    ax.plot(x, gauss(x, math.sqrt(2 * nbar + 1)), color=INK, lw=1.8,
            label=r"Gaussian, $\sigma^2 = (2\bar n+1)\,Q_{\rm zp}^2$")
    ax.set_xlabel(r"$Q\,/\,Q_{\rm zp}$")
    ax.set_ylabel(r"$P(Q)\;\times Q_{\rm zp}$")
    ax.set_title(r"A thermal mode ($\bar n = 1$): its number states, "
                 r"weighted by $p_n$, add up to a Gaussian (Mehler)",
                 loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
              fontsize=7.8)
    ax.set_xlim(-6, 6)
    save(fig, "thermal-is-a-sum-of-number-states.svg")


def fig_inverse_transform():
    zs = (0.31, -1.20, -0.05)
    z = np.linspace(-3.2, 3.2, 641)
    x = np.linspace(-4.2, 4.2, 841)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.2),
                               gridspec_kw={"wspace": 0.32})
    a.plot(z, stats.norm.cdf(z), color=C[0], lw=2)
    a.set_xlabel(r"a normal number $z$")
    a.set_ylabel(r"$u = \Phi(z)$")
    a.set_title(r"1. a normal number $\to$ a uniform $u$")
    b.plot(x, F1(x), color=C[1], lw=2)
    b.set_xlabel(r"$Q\,/\,Q_{\rm zp}$")
    b.set_ylabel(r"$F_1(Q) = \Phi(x) - x\,\phi(x)$")
    b.set_title(r"2. $u \to Q = F_1^{-1}(u)$, one quantum")
    for k, zk in enumerate(zs):
        u = stats.norm.cdf(zk)
        q = F1_inverse(u)[0]
        col = C[2 + k]
        a.plot([zk, zk], [0, u], color=col, lw=1, ls="--")
        a.plot([zk, 3.2], [u, u], color=col, lw=1, ls="--")
        a.plot(zk, u, "o", color=col, ms=4)
        b.plot([-4.2, q], [u, u], color=col, lw=1, ls="--")
        b.plot([q, q], [u, 0], color=col, lw=1, ls="--")
        b.plot(q, u, "o", color=col, ms=4)
        b.annotate(f"z = {zk:+.2f} → Q = {q:+.2f} Q$_{{zp}}$", (q, u),
                   textcoords="offset points",
                   xytext=((8, -12), (8, 4), (10, -16))[k], fontsize=7.5,
                   color=col)
    for ax in (a, b):
        ax.set_ylim(0, 1)
    save(fig, "one-quantum-inverse-transform.svg")


def fig_draws():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from molbuilder.distribution import of_state
    from molbuilder.oscillator import Oscillator
    from molbuilder.oscillator_state import level, thermal
    from molbuilder.sampling import normal_stream
    osc = Oscillator(1600.0)
    z = normal_stream((11, 0, 0), 40000)          # seed 11, no mode's stream
    one = of_state(level(1).on(osc)).draw(z)
    warm = of_state(thermal(mean_quanta=1.0).on(osc)).draw(z)
    x = np.linspace(-5.5, 5.5, 1101)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.0),
                               gridspec_kw={"wspace": 0.25}, sharey=True)
    bins = np.linspace(-5.5, 5.5, 89)
    a.hist(warm, bins=bins, density=True, color=C[0], alpha=0.35,
           histtype="stepfilled", label="40 000 draws")
    a.plot(x, gauss(x, math.sqrt(3.0)), color=C[0], lw=2,
           label=r"Gaussian, $\sigma = \sqrt{3}\,Q_{\rm zp}$")
    a.set_title(r"thermal, $\bar n = 1$: $Q = \sigma z$")
    b.hist(one, bins=bins, density=True, color=C[1], alpha=0.35,
           histtype="stepfilled", label="40 000 draws")
    b.plot(x, psi2(1, x), color=C[1], lw=2, label=r"$|\psi_1|^2$")
    b.set_title(r"one quantum: $Q = F_1^{-1}(\Phi(z))$")
    for ax in (a, b):
        ax.set_xlabel(r"$Q\,/\,Q_{\rm zp}$")
        ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
        ax.set_ylim(0, 0.40)
    a.set_ylabel(r"$P(Q)\;\times Q_{\rm zp}$")
    fig.suptitle("molbuilder's draws (dist.of_state(state).draw) against "
                 "the density they must follow", fontsize=10.5, y=1.03)
    save(fig, "draws-follow-the-density.svg")


def fig_snapshot_cloud():
    """One atom's place over many snapshots: a bend (1600 cm-1) and a
    stretch (3700 cm-1), rows L1 = (0, 0, 0.30), L2 = (0.50, 0, 0); left
    every mode thermal at 300 K, right the bend after one photon."""
    rng = np.random.default_rng(7)
    qzp1, qzp2 = math.sqrt(16.8576 / 1600.0), math.sqrt(16.8576 / 3700.0)
    n = 6000
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    q2 = qzp2 * z2                                   # stretch: cold, Q_zp
    q1_thermal = qzp1 * z1                           # bend: cold, Q_zp
    u = stats.norm.cdf(-np.abs(z1))
    grid = np.linspace(-12, 0, 24001)
    left = np.interp(u, F1(grid), grid)
    q1_photon = -np.sign(z1) * left * qzp1
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4), sharex=True,
                            sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, q1, title, col in (
            (axs[0], q1_thermal, "every mode thermal at 300 K", C[0]),
            (axs[1], q1_photon, "the bend after one photon (one quantum)",
             C[1])):
        # THE POINTS AS ONE PICTURE inside the vector figure: 12 000 of
        # them as vectors made a 1.4 MB file.
        ax.scatter(0.50 * q2, 0.30 * q1, s=2, color=col, alpha=0.25,
                   lw=0, rasterized=True)
        ax.plot(0, 0, "+", color=INK, ms=10, mew=1.5)
        ax.set_title(title)
        ax.set_xlabel(r"the atom's move along x (Å): $Q_2\,L_{2,x}$")
        ax.set_aspect("equal")
    axs[0].set_ylabel(r"along z (Å): $Q_1\,L_{1,z}$")
    lim = 0.12
    axs[0].set_xlim(-lim, lim)
    axs[0].set_ylim(-lim, lim)
    fig.suptitle("One atom's place over 6000 snapshots: the photon "
                 "excites one mode's factor alone", fontsize=10.5, y=1.02)
    save(fig, "one-atom-over-snapshots.svg")


def fig_mirror():
    x = np.linspace(-4.5, 4.5, 901)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.plot(x, psi2(1, x), color=C[1], lw=2, label=r"$|\psi_1|^2$, even")
    for zk, col, height in ((0.85, C[2], 0.36), (-1.20, C[4], 0.47)):
        q = F1_inverse(stats.norm.cdf(-abs(zk)))[0] * -np.sign(zk)
        for s, mk in ((1, "o"), (-1, "s")):
            ax.plot(s * q, psi2(1, s * q), mk, color=col, ms=6)
            ax.plot([s * q, s * q], [psi2(1, q), height],
                    color=col, lw=0.8, ls=":")
        ax.annotate("", xy=(-q, height), xytext=(q, height),
                    arrowprops=dict(arrowstyle="<->", color=col, lw=1))
        ax.text(0, height + 0.015,
                f"z = {zk:+.2f} → Q = {q:+.2f};  −z → −Q",
                ha="center", fontsize=7.8, color=col)
    ax.set_xlabel(r"$Q\,/\,Q_{\rm zp}$")
    ax.set_ylabel(r"$P(Q)\;\times Q_{\rm zp}$")
    ax.set_title(r"Two mirrored pairs: $-z$ gives exactly $-Q$, a draw from the "
                 r"same even distribution")
    ax.set_ylim(0, 0.58)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "mirrored-pair.svg")


# ---------------------------------------------------------------------- #
#  § 2e: a state as a list, the steps on it, the frames from it           #
# ---------------------------------------------------------------------- #
def _list_density(x, p):
    """P(x) of a list over the levels, sum_n p_n |psi_n(x)|^2."""
    return sum(pn * psi2(k, x) for k, pn in enumerate(p) if pn)


def _lists(nbar: float = 1.0, n0: int = 3, nmax: int = 13):
    """Four states as lists over the counts 0 .. nmax-1, each with its
    P(x) (science § 2e.1's table): thermal, one quantum added to it, one
    quantum taken from it, n0 quanta exactly."""
    n = np.arange(nmax)
    th = np.array([thermal_p(k, nbar) for k in n])
    added = np.array([k * nbar ** (k - 1) / (nbar + 1.0) ** (k + 1)
                      if k else 0.0 for k in n])
    taken = np.array([(k + 1) * nbar ** k / (nbar + 1.0) ** (k + 2)
                      for k in range(60)])
    number = (n == n0).astype(float)
    x = np.linspace(-7, 7, 801)
    return n, x, [
        (fr"thermal, $\bar n = {nbar:g}$", th,
         gauss(x, math.sqrt(2 * nbar + 1))),
        (fr"one photon on it ($\bar n = {nbar:g}$)", added,
         photon_added(x, nbar)),
        (fr"one quantum taken from it ($\bar n = {nbar:g}$)", taken[:nmax],
         _list_density(x, taken)),
        (fr"{n0} quanta exactly", number, psi2(n0, x)),
    ]


def fig_lists():
    n, x, rows = _lists()
    fig, axs = plt.subplots(len(rows), 2, figsize=(7.6, 7.4),
                            gridspec_kw={"width_ratios": [1, 1.5],
                                         "hspace": 0.55, "wspace": 0.25})
    for i, ((title, p, dens), mean) in enumerate(zip(rows, (1, 3, 2, 3))):
        a, b = axs[i]
        a.bar(n, p, color=C[i], width=0.7)
        a.set_ylim(0, 1.05 if p.max() > 0.6 else 0.6)
        a.set_xticks(range(0, len(n), 2))
        a.set_title(title, loc="left")
        a.text(0.97, 0.85, f"mean {mean:g} quant{'um' if mean == 1 else 'a'}",
               transform=a.transAxes, ha="right", fontsize=8.5, color=INK)
        b.plot(x, dens, color=C[i], lw=2)
        b.fill_between(x, 0, dens, color=C[i], alpha=0.15)
        b.set_xlim(-7, 7)
        b.set_ylim(0, None)
        if i == len(rows) - 1:
            a.set_xlabel("n, the number of quanta")
            b.set_xlabel(r"$Q\,/\,Q_{\rm zp}$")
        a.set_ylabel(r"$p_n$")
        b.set_ylabel(r"$P(Q)\times Q_{\rm zp}$")
    fig.suptitle(r"A state is a list $p_n$ (left); where the atoms are follows "
                 r"from it, $P(Q) = \sum_n p_n|\psi_n(Q)|^2$ (right)",
                 y=0.995, fontsize=10.5)
    save(fig, "a-state-is-a-list.svg")


def fig_steps_on_a_list(nbar: float = 1.0, nmax: int = 11):
    """What adding and removing a quantum does to a warm mode's list."""
    n = np.arange(nmax)
    th = np.array([thermal_p(k, nbar) for k in n])
    add = np.array([k * th[k - 1] if k else 0.0 for k in n]) / (nbar + 1.0)
    rem = np.array([(k + 1) * thermal_p(k + 1, nbar) for k in n]) / nbar
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    width = 0.27
    for j, (p, label, col) in enumerate((
            (th, fr"thermal, mean $\bar n = {nbar:g}$", C[0]),
            (add, r"one quantum added: mean $2\bar n + 1 = 3$", C[1]),
            (rem, r"one quantum removed: mean $2\bar n = 2$", C[2]))):
        ax.bar(n + (j - 1) * width, p, width=width, color=col, label=label)
    ax.set_xticks(n)
    ax.set_xlabel("n, the number of quanta")
    ax.set_ylabel(r"$p_n$")
    ax.set_title("A detected event changes the list: the more quanta a mode "
                 "holds, the likelier the event")
    ax.legend(frameon=False)
    save(fig, "a-step-changes-the-list.svg")


def fig_worked_frames(nbar: float = 1.0):
    """§ 2e.3's worked chain: one quantum on a warm mode against the
    thermal state of the same mean, each with its three frames."""
    x = np.linspace(-8, 8, 801)
    exact = photon_added(x, nbar)
    s2 = 4 * nbar + 3                       # <x^2> of both, 7 at nbar = 1
    stand_in = gauss(x, math.sqrt(s2))
    m4 = 3 * (12 * nbar ** 2 + 16 * nbar + 5)
    a = math.sqrt(m4 / s2)
    w = s2 / (2 * a * a)
    b = math.sqrt(3 * s2)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.plot(x, exact, color=C[1], lw=2,
            label=r"one photon on the warm mode, $\langle Q^4\rangle = 99$")
    ax.plot(x, stand_in, color=C[0], lw=1.6, ls="--",
            label=r"thermal of the same mean 3, $\langle Q^4\rangle = 147$")
    for q, wt in ((0.0, 1 - 2 * w), (a, w), (-a, w)):
        ax.vlines(q, 0, 0.5 * wt, color=C[1], lw=3)
    for q, wt in ((0.0, 2 / 3), (b, 1 / 6), (-b, 1 / 6)):
        ax.vlines(q + 0.12, 0, 0.5 * wt, color=C[0], lw=3, alpha=0.6)
    ax.text(-a - 0.15, 0.5 * w + 0.01, f"±{a:.3f}, weight {w:.4f}",
            color=C[1], ha="right", fontsize=8)
    ax.text(b + 0.3, 0.5 / 6 + 0.01, f"±{b:.3f}, weight 1/6", color=C[0],
            ha="left", fontsize=8)
    ax.text(0.15, 0.5 * (1 - 2 * w) + 0.01, f"0, weight {1 - 2 * w:.3f}",
            color=C[1], fontsize=8)
    ax.set_xlabel(r"$Q\,/\,Q_{\rm zp}$")
    ax.set_ylabel(r"$P(Q)\times Q_{\rm zp}$; frames' weights × 1/2")
    ax.set_title("The same width, another shape: three frames each "
                 r"($\bar n = 1$, one quantum added)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_xlim(-8, 8)
    ax.set_ylim(0, 0.36)
    save(fig, "the-worked-chain-frames.svg")


def fig_order_of_events(nbar: float = 1.0, nmax: int = 10):
    """Two events in either order on a warm mode (science § 2e.2): one
    quantum added and one removed -- p_n = (n+1)^2 t^n and n^2 t^n over
    their sums, t = nbar / (nbar + 1), the second the first one level up."""
    n = np.arange(nmax)
    t = nbar / (nbar + 1.0)
    big = np.arange(400)
    add_then_remove = (n + 1) ** 2 * t ** n / float(((big + 1) ** 2 * t ** big).sum())
    remove_then_add = n ** 2 * t ** n / float((big ** 2 * t ** big).sum())
    means = (float((big * (big + 1) ** 2 * t ** big).sum() / ((big + 1) ** 2 * t ** big).sum()),
             float((big ** 3 * t ** big).sum() / (big ** 2 * t ** big).sum()))
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True,
                            gridspec_kw={"wspace": 0.12})
    for ax, p_n, title, col, mean in (
            (axs[0], add_then_remove, "added, then removed", C[1], means[0]),
            (axs[1], remove_then_add, "removed, then added", C[2], means[1])):
        ax.bar(n, p_n, color=col, width=0.7)
        frac = Fraction(mean).limit_denominator(12)
        ax.set_title(f"{title}: mean {frac.numerator}/{frac.denominator}",
                     loc="left")
        ax.set_xticks(n)
        ax.set_xlabel("n, the number of quanta")
    axs[0].set_ylabel(r"$p_n$")
    axs[1].annotate(r"$p_0 = 0$ exactly", xy=(0, 0.001), xytext=(-0.45, 0.178),
                    arrowprops={"arrowstyle": "->", "color": INK},
                    fontsize=8.5, color=INK)
    fig.suptitle(fr"Order matters: one quantum added and one removed on a "
                 fr"warm mode ($\bar n = {nbar:g}$)", y=1.02, fontsize=10.5)
    save(fig, "order-of-events.svg")


# ---------------------------------------------------------------------- #
#  § 2b.6, § 5.1, § 5.4 and § 5.6: the bond check, the Gauss-Hermite      #
#  frames, and the probe's nodes re-weighted -- on the carried methanol   #
# ---------------------------------------------------------------------- #
def _methanol():
    """The carried methanol's vibration, read as a person's script reads
    it (`carried_run`)."""
    from molbuilder.postprocess import vibration
    return vibration(carried_run("methanol"))


def fig_bond_check():
    """§ 2b.6: the straight line against the arc (closed form), then the
    carried methanol's two cases -- O-H along the torsion (mode 1), C-O
    along the C-O stretch (mode 3) -- each bond's change split into its
    first-order part and its straight-line stretch, read against the
    bond's zero-point width, with the outer frames of 3, 5 and 7 at 300 K.
    One colour, one meaning, in every panel: the straight-line stretch red,
    the first-order part green, the zero-point width blue."""
    from molbuilder.postprocess import states
    v = _methanol()
    warm = states.thermal(temperature_k=300.0)
    bonds = list(v.bonds)
    oh, co = bonds.index((1, 5)), bonds.index((0, 1))
    width = np.asarray(v.bond_zero_point_widths_ang)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(9.6, 3.3),
                                  gridspec_kw={"wspace": 0.52,
                                               "width_ratios": [1, 1.25, 1.25]})
    # (a) the arc a turning atom follows, and the straight line drawn for it
    r, d = 1.0, 0.75
    th = np.linspace(0.0, math.atan2(d, r), 60)
    a.plot(r * np.cos(th), r * np.sin(th), color=INK, lw=2,
           label="the turn: length kept")
    a.plot([r, r], [0.0, d], color=C[4], lw=2, ls="--",
           label="the frames' straight line")
    a.plot([0, r], [0, d], color=INK, lw=0.8, ls=":")
    a.plot([0, r], [0, 0], color=INK, lw=1.2)
    on_arc = (r * math.cos(th[-1]), r * math.sin(th[-1]))
    a.plot([on_arc[0], r], [on_arc[1], d], color=C[1], lw=3.5,
           solid_capstyle="butt",
           label=r"the straight-line stretch $\approx d^2/2r$")
    a.plot(0, 0, "o", color=INK, ms=9)
    a.plot(r, 0, "o", color=INK, ms=7, mfc="white")
    a.plot(r, d, "o", color=C[4], ms=7)
    a.text(r + 0.06, d / 2, r"$d$", color=INK, fontsize=10)
    a.text(r / 2, -0.12, r"$r$", color=INK, fontsize=10, ha="center")
    a.set_xlim(-0.1, 1.3)
    a.set_ylim(-0.95, 0.95)
    a.set_aspect("equal")
    a.axis("off")
    a.set_title("a turn drawn as a straight line", loc="left")
    a.legend(frameon=False, loc="lower left", fontsize=7.8,
             bbox_to_anchor=(-0.08, -0.02))
    for ax, k, bond, title in ((b, 1, oh, "O–H along the torsion (mode 1)"),
                               (c, 3, co, "C–O along the C–O stretch (mode 3)")):
        m = v.mode(k)
        outer = [m.bind(warm).frames(n).q_amu12_ang[:, 0].max()
                 for n in (3, 5, 7)]
        q = np.linspace(-1.1 * outer[-1], 1.1 * outer[-1], 241)
        bs = m.bond_stretches(q)
        first = bs.first_order_ang[:, bond]
        stretch = bs.straight_line_stretch_ang[:, bond]
        w = width[bond]
        ax.axhline(0.0, color=INK, lw=0.6)
        ax.axhspan(-w, w, color=C[0], alpha=0.10, lw=0)
        ax.axhline(w, color=C[0], lw=1, ls="--")
        ax.text(q[-1], -w - 0.006, f"shaded: ± the bond's\n"     # narrow: clear of
                                   f"zero-point width,\n"        # the stretch's line
                                   f"{w:.4f} Å",
                color=INK, fontsize=7.3, va="top", ha="right")
        ax.plot(q, first, color=C[2], lw=2, label="first-order part $sQ$")
        ax.plot(q, stretch, color=C[1], lw=2, label="straight-line stretch")
        for n, qo, mk in zip((3, 5, 7), outer, ("o", "s", "D")):
            at = m.bond_stretches([qo])
            s_at = at.straight_line_stretch_ang[0, bond]
            ax.plot([qo, -qo], [s_at, s_at], mk, color=C[1], ms=5, mfc="white")
            if k == 3:          # the stretch's change is its first-order part
                f_at = at.first_order_ang[0, bond]
                ax.plot([qo], [f_at], mk, color=C[2], ms=5, mfc="white")
                ax.annotate(f"{n} frames", (qo, f_at), textcoords="offset points",
                            xytext=(-46, 2), fontsize=7, color=INK)
            else:               # three frames' label above its point, off the width's line
                ax.annotate(f"{n} frames", (qo, s_at), textcoords="offset points",
                            xytext=(6, 2 if n == 3 else -6), fontsize=7, color=INK)
        ax.set_xlabel(r"the mode's coordinate $Q$ (amu$^{1/2}$·Å)")
        ax.set_ylabel("the bond's change (Å)")
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, loc="upper center", fontsize=7.8)
    b.set_ylim(-0.21, 0.45)          # room below the band for its label
    c.set_ylim(-0.2, 0.26)
    fig.suptitle("The bond check on the carried methanol, 300 K: outer frames "
                 "of 3, 5 and 7 marked", fontsize=10.5, y=1.03)
    save(fig, "a-straight-line-across-a-bond.svg")


def fig_gauss_hermite():
    """§ 5.1: the bell curve's 3, 5 and 7 Gauss-Hermite frames, each at the
    curve's height, its weight written beside it, and the share of the
    motion beyond the outermost pair shaded (closed form)."""
    u = np.linspace(-4.6, 4.6, 921)
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.4), sharex=True,
                            gridspec_kw={"hspace": 0.35})
    for ax, m, col in zip(axs, (3, 5, 7), (C[0], C[1], C[2])):
        x, w = special.roots_hermitenorm(m)
        w = w / w.sum()
        out = x.max()
        beyond = 2.0 * stats.norm.cdf(-out)
        ax.plot(u, stats.norm.pdf(u), color=INK, lw=1.6)
        for side in (-1, 1):
            tail = u[side * u >= out]
            ax.fill_between(tail, 0, stats.norm.pdf(tail), color=col,
                            alpha=0.35, lw=0)
        ax.vlines(x, 0, stats.norm.pdf(x), color=col, lw=2.2)
        ax.plot(x, stats.norm.pdf(x), "o", color=col, ms=5)
        for xj, wj in zip(x, w):
            if xj >= 0:
                ax.annotate(f"{wj:.3g}" if wj > 1e-3 else f"{wj:.1e}",
                            (xj, stats.norm.pdf(xj)), textcoords="offset points",
                            xytext=(4, 3), fontsize=7.5, color=INK)
        ax.text(0.99, 0.82, f"{m} frames: outermost ±{out:.2f} σ,\n"
                            f"{100 * beyond:.2g} % of the motion beyond them",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                color=INK)
        ax.set_ylim(0, 0.46)
        ax.set_ylabel("density")
    axs[-1].set_xlabel(r"$u = Q/\sigma$")
    axs[0].set_title("Gauss–Hermite frames on the bell curve, each frame's "
                     "weight beside it;\nshaded, the motion beyond the "
                     "outermost pair", loc="left", fontsize=9.5)
    save(fig, "gauss-hermite-frames.svg")


def fig_probe_reweighted():
    """§ 5.4 and § 5.6: the carried methanol's torsion (mode 1), its three
    probe nodes placed for 300 K, re-weighted for 77 K and 600 K by
    ``probe.at`` -- each temperature's density, its weights at the nodes,
    and the 600 K motion beyond the outer nodes shaded."""
    from molbuilder.postprocess import states
    v = _methanol()
    m = v.mode(1)
    probe = m.probe
    nodes = np.asarray(probe.q_amu12_ang, dtype=float)
    out = nodes.max()
    q = np.linspace(-1.6, 1.6, 801)
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    rows = []
    for t, col, ls in ((77.0, C[0], "--"), (300.0, C[2], "-"),
                       (600.0, C[1], "-.")):
        s = m.bind(states.thermal(temperature_k=t)).spread_amu12_ang
        dens = gauss(q, s)
        ax.plot(q, dens, color=col, lw=1.8, ls=ls,
                label=f"{t:.0f} K, spread {s:.3f} amu$^{{1/2}}$·Å")
        weights = probe.at(temperature_k=t).weights
        rows.append((t, weights, 2.0 * stats.norm.cdf(-out / s)))
        if t == 600.0:
            for side in (-1, 1):
                tail = q[side * q >= out]
                ax.fill_between(tail, 0, gauss(tail, s), color=col,
                                alpha=0.25, lw=0)
            ax.annotate(f"{100 * rows[-1][2]:.3g} % of the 600 K motion\n"
                        "lies beyond the outer nodes", (out + 0.18,
                                                        gauss(out + 0.18, s)),
                        textcoords="offset points", xytext=(18, 26),
                        fontsize=8, color=INK,
                        arrowprops={"arrowstyle": "->", "color": INK,
                                    "lw": 0.8})
    ymax = ax.get_ylim()[1]
    ax.vlines(nodes, 0, ymax * 0.97, color=INK, lw=1, ls=":")
    text = "weights at the nodes (0, ±{:.4f}):\n".format(out) + "\n".join(
        f"{t:.0f} K: {w[0]:.3f}, {w[1]:.3f}, {w[2]:.3f}" for t, w, _ in rows)
    ax.text(0.01, 0.97, text, transform=ax.transAxes, va="top", fontsize=8,
            color=INK, family="monospace")
    ax.set_xlabel(r"the torsion's coordinate $q$ (amu$^{1/2}$·Å)")
    ax.set_ylabel(r"density, per amu$^{1/2}$·Å")
    ax.set_ylim(0, ymax)
    ax.set_title("The torsion's three probe nodes, placed for 300 K, "
                 "re-weighted for 77 K and 600 K", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    save(fig, "the-probe-nodes-at-another-temperature.svg")


# ---------------------------------------------------------------------- #
#  vibrational-optical-response.md § 3.2b: the Raman step and the verdict  #
# ---------------------------------------------------------------------- #
#: THE RAMAN-ACTIVE STRETCH OF THE CARRIED CO2 AT THE FORCE-CONSTANT STEP,
#: Å⁴/amu at 633 nm -- the same calculation made under the other step rule
#: by `tests/test_siesta_raman_step_e2e.py`, not carried (science § 3.2b,
#: measured 2026-12-14); beside the carried run's own strength at half its
#: zero-point amplitude, the default, it measures the curve's term,
#: (d/l)^2/3 of R at a push d -- the two 0.14 % apart, so typed to the
#: digits that difference needs.
_CO2_STRETCH_AT_FC_STEP_A4_AMU = 45.3846


def _raman_pushes(run, laser_nm=633.0):
    """Each mode's push of its most-moving atom, Å, under the two rules
    (:func:`_pushes`), and the Raman view at the laser."""
    from molbuilder.postprocess import raman_view, vibration
    rv = raman_view(run, laser_nm=laser_nm)
    return rv, _pushes(vibration(run), rv.delta_ang)


def _pushes(v, delta):
    """Each mode of ``v``'s push of its most-moving atom, Å, under each
    Raman step rule (`vibration.raman_step_q`, f = 1/2 for the zero-point
    fraction), the force-constant displacement ``delta`` Å."""
    from molbuilder.postprocess import RAMAN_STEPS, raman_step_q
    from molbuilder.vibration import largest_move
    out = {}
    for rule, f in ((RAMAN_STEPS[0], None), (RAMAN_STEPS[1], 0.5)):
        row = []
        for m in v.modes:
            L = m.eigenvector_canonical_over_atoms_per_amu12
            dq, _ = raman_step_q(rule, L, delta_ang=delta,
                                 frequency_cm1=m.frequency_cm1,
                                 has_imag=m.has_imag, zero_point_fraction=f)
            row.append(dq * largest_move(L))
        out[rule] = np.array(row)
    return out


def fig_vor_step_errors():
    """The two errors a central difference carries, against the push of
    the most-moving atom, relative to the band's strength: the curve's term
    of an allowed mode, (d/l)^2/3, growing as d^2; a leftover that does not
    shrink with the step, |e+ - e-|^2/4 dQ^2, growing as 1/d^2 -- drawn as
    large as the largest leftover the carried CO2 holds, as if it were such
    a leftover; a mixing of two modes, the same at every push; the default
    share.  Under them, the pushes of the carried runs' modes under the two
    rules (the methanol's as a SIESTA run would push them).  The carried
    CO2 is run at half its zero-point amplitude, so its band and its
    leftover are that rule's, each at its own mode's push."""
    from molbuilder.postprocess import RAMAN_STEPS, vibration
    from molbuilder.spectra.activity import DEFAULT_ACTIVITY_SHARE
    rv, co2 = _raman_pushes(carried_run("CO2"))
    delta = rv.delta_ang
    meoh = _pushes(vibration(carried_run("methanol")), delta)
    band = max(rv.modes, key=lambda m: m.strength_laser_a4_amu)
    d_half = co2[RAMAN_STEPS[1]][band.index_1based - 1]
    rel = (_CO2_STRETCH_AT_FC_STEP_A4_AMU - band.strength_laser_a4_amu) \
        / band.strength_laser_a4_amu
    ell = np.sqrt((delta ** 2 - d_half ** 2) / (3.0 * rel))
    # THE LARGEST UNDER THE BAND, at its own mode's push under the run's rule.
    under = sorted(rv.modes, key=lambda m: m.relative)[-2]
    leftover = under.relative
    d_left = co2[RAMAN_STEPS[1]][under.index_1based - 1]

    d = np.logspace(-3, np.log10(0.3), 400)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.loglog(d, (d / ell) ** 2 / 3.0, color=C[0], lw=2,
              label=rf"the curve: $(d/\ell)^2/3$ of an allowed mode's $R$, "
                    rf"$\ell$ = {ell:.2f} Å")
    ax.loglog(d, leftover * (d_left / d) ** 2, color=C[1], lw=2, ls="--",
              label=r"a leftover that does not shrink with the step: "
                    r"$\propto 1/\delta Q^2$")
    ax.axhline(leftover, color=C[1], lw=1.2, ls=":",
               label=f"a mixing of two modes, the same at every push "
                     f"({leftover:.1e})")
    ax.axhline(DEFAULT_ACTIVITY_SHARE, color=INK, lw=1.2,
               label="the default share: a ten-thousandth of the strongest")
    ax.set_xlim(d[0], d[-1])
    ax.set_ylim(1e-9, 1.0)
    ax.set_xlabel("push of the most-moving atom, $d$ (Å)")
    ax.set_ylabel("relative to the band's strength")
    # THE PUSHES, as two rows of ticks at the bottom: each rule, each run.
    rows = ((RAMAN_STEPS[0], "force-constant displacement", 3e-9),
            (RAMAN_STEPS[1], "half the zero-point amplitude", 1e-8 * 1.6))
    for rule, words, y in rows:
        ax.plot(co2[rule], np.full(len(co2[rule]), y), "|", color=C[2],
                ms=12, mew=2)
        ax.plot(meoh[rule], np.full(len(meoh[rule]), y * 1.6), "|",
                color=C[4], ms=9, mew=1.5)
        ax.text(1.05e-3, y * 1.05, words, fontsize=7.8, color=INK,
                va="center")
    ax.plot([], [], "|", color=C[2], ms=10, mew=2,
            label="the carried CO₂'s modes, pushed by each rule")
    ax.plot([], [], "|", color=C[4], ms=9, mew=1.5,
            label="the carried methanol's modes, as a SIESTA run would push them")
    cross = d_left * np.sqrt(leftover / DEFAULT_ACTIVITY_SHARE)
    ax.annotate(f"such a leftover crosses the share\nat a push of {cross:.4f} Å",
                xy=(cross, DEFAULT_ACTIVITY_SHARE), xytext=(1.6e-3, 2e-2),
                fontsize=7.8, color=C[1],
                arrowprops=dict(arrowstyle="->", color=C[1], lw=1))
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.14), frameon=False,
              fontsize=7.8, ncol=1)
    ax.set_title("What the Raman step does to a central difference",
                 loc="left")
    save(fig, "raman-step-errors.svg", chapter=VOR)


def fig_vor_co2_strengths():
    """The carried CO2's Raman strengths at 633 nm along z, static beside
    them, on a log axis: the cut a ten-thousandth of the strongest draws,
    the line a share of a millionth would draw, the band floor, and the
    widest gap among the strengths, bracketed -- every number the view's."""
    from molbuilder.postprocess import raman_view
    from molbuilder.spectra.activity import CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU
    run = carried_run("CO2")
    rv = raman_view(run, laser_nm=633.0)
    wide = raman_view(run, laser_nm=633.0, activity_share=1e-6)
    names = {1: "bend", 2: "bend", 3: "antisymmetric\nstretch",
             4: "symmetric\nstretch"}
    x = np.arange(len(rv.modes))
    laser = [m.strength_laser_a4_amu for m in rv.modes]
    static = [m.strength_static_a4_amu for m in rv.modes]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.vlines(x - 0.08, 1e-20, laser, color=C[0], lw=3)
    ax.plot(x - 0.08, laser, "o", color=C[0], ms=6,
            label=f"at {rv.laser_nm:g} nm, the strength the verdict reads")
    ax.plot(x + 0.08, static, "o", mfc="white", mec=C[3], mew=1.6, ms=6,
            label="static, beside it")
    ax.set_yscale("log")
    cut = rv.cut["cut_a4_amu"]
    ax.axhline(cut, color=INK, lw=1.4,
               label=f"the cut, a ten-thousandth of the strongest: {cut:.3g} Å⁴/amu")
    ax.axhline(wide.cut["cut_a4_amu"], color=INK, lw=1.0, ls="--",
               label=f"at a share of a millionth: {wide.cut['cut_a4_amu']:.3g} Å⁴/amu")
    ax.axhline(CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU, color="#9aa5b1", lw=1.0,
               ls=":", label="the band floor: the strongest must lie above it")
    up, lo = rv.cut["above_gap_a4_amu"], rv.cut["below_gap_a4_amu"]
    bx = len(rv.modes) - 0.45
    ax.annotate("", xy=(bx, lo), xytext=(bx, up),
                arrowprops=dict(arrowstyle="<->", color=C[1], lw=1.4))
    ax.text(bx + 0.06, np.sqrt(up * lo),
            f"the widest gap,\n{rv.cut['widest_gap_decades']:.1f} decades:\n"
            f"information,\nnever deciding", color=C[1], fontsize=8,
            va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m.index_1based}: {names[m.index_1based]}\n"
                        f"{m.frequency_cm1:.1f} cm⁻¹\n"
                        f"{'Raman-active' if m.raman_active else 'inactive'}"
                        for m in rv.modes], fontsize=8)
    ax.set_xlim(-0.5, len(rv.modes) + 0.35)
    ax.set_ylim(1e-19, 1e4)
    ax.set_ylabel("Raman strength $R(\\hat z)$ (Å⁴/amu)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.26), frameon=False,
              fontsize=7.8)
    ax.set_title("The carried CO₂ at 633 nm: one Raman-active mode",
                 loc="left")
    save(fig, "co2-raman-strengths.svg", chapter=VOR)


def fig_vor_pair_weight(laser_nm: float = 633.0):
    """What one pair of states weighs in the polarizability, per unit of its
    oscillator strength, ``1/(gap^2 - w^2)`` (§ 3.1a), against its gap: static
    and at a laser, in units of a 1 eV pair's static weight, on log axes --
    a pair below the laser's energy weighs against (dotted), one near it
    very much, one far above it as in the static limit."""
    w_laser = 1239.84193 / laser_nm
    gap = np.geomspace(0.3, 45.0, 2000)
    static = 1.0 / gap**2
    at = 1.0 / (gap**2 - w_laser**2)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.axvspan(10.0, 20.0, color="#e5e7eb", lw=0)
    ax.text(14.1, 8, "where a basis\nstops describing:\nDZP ~10 eV,\n"
            "a fuller one\n~20 eV", ha="center", va="top", fontsize=7.6,
            color=INK)
    ax.plot(gap, static, color=C[0], lw=2)
    below, above = gap < w_laser, gap > w_laser
    ax.plot(gap[above], np.abs(at[above]), color=C[1], lw=2)
    ax.plot(gap[below], np.abs(at[below]), color=C[1], lw=2, ls=":")
    ax.axvline(w_laser, color=C[1], lw=1, ls="--")
    ax.text(w_laser * 1.06, 40, f"the laser,\n{laser_nm:g} nm\n"
            f"= {w_laser:.2f} eV", color=INK, fontsize=7.8, va="top")
    ax.axvline(3 * 13.605693, color=INK, lw=1)
    ax.text(3 * 13.605693 * 0.97, 40, "3 Ry\n= 40.8 eV", color=INK,
            fontsize=7.8, ha="right", va="top")
    ax.text(0.33, 1.0 / 0.33**2 * 0.55, "static, 1/gap²", color=C[0],
            fontsize=8.5, va="top")
    ax.text(0.33, 1.0 / abs(0.33**2 - w_laser**2) * 0.6,
            f"at {laser_nm:g} nm: below the laser it\nweighs against (dotted)",
            color=C[1], fontsize=8.5, va="top")
    ax.annotate("far above the laser the two\nweigh alike; statically a\n"
                "40 eV pair counts 1/400 of\na 2 eV pair", xy=(25, 1 / 25**2),
                xytext=(2.3, 2.2e-4), fontsize=7.8, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.3, 45); ax.set_ylim(1e-4, 60)
    ax.set_xlabel("the pair's gap (eV)")
    ax.set_ylabel("weight per unit strength\n(a 1 eV pair's static = 1)")
    ax.set_title("What one pair of states weighs in the polarizability",
                 loc="left")
    save(fig, "pair-weight.svg", chapter=VOR)


#: The junction's equilibrium optical call at 3 Ry, 16 ranks, 8.1 h (a
#: person's run, 2026-12-05; § 3.1a): (cutoff in eV, the pairs SIESTA
#: computes up to it by its own rule -- `Src/transition_rate.F`: the lower
#: state filled and the upper one empty by their 300 K occupations, the pair
#: more than 1e-3 Ry wide, kept to two broadenings above the cutoff; the last
#: row's at 3 Ry -- and the polarizability volume in Å³,
#: static, at 633 nm and at 785 nm; None at or under the laser, where the
#: integral refuses, and at 633 nm's 2.0 eV, just above it, left out).
_JUNCTION_CUTS = (
    (1.0, 1600, 226408.1, None, None),
    (1.5, 4343, 227356.2, None, None),
    (2.0, 10423, 227685.1, None, -16798.7),
    (2.5, 17672, 227952.1, -9207.2, -16253.5),
    (3.0, 28130, 228118.8, -8837.2, -15994.9),
    (4.0, 63703, 228529.9, -8256.7, -15488.2),
    (5.0, 113783, 228927.8, -7764.0, -15033.6),
    (6.0, 179868, 229176.4, -7477.7, -14761.7),
    (7.0, 253212, 229305.8, -7335.4, -14624.2),
    (8.0, 330998, 229443.1, -7187.9, -14480.5),
    (10.0, 482065, 229617.0, -7004.6, -14300.6),
    (12.0, 652442, 229722.4, -6895.7, -14192.9),
    (15.0, 937680, 229811.1, -6805.0, -14102.9),
    (20.0, 1393492, 229868.8, -6746.6, -14044.7),
    (25.0, 1708175, 229883.6, -6731.7, -14029.9),
    (30.0, 2166362, 229891.3, -6723.9, -14022.2),
    (35.0, 2748511, 229896.7, -6718.5, -14016.7),
    (40.82, 3311801, 229900.1, -6715.1, -14013.3),
)
_JUNCTION_HOURS_AT_3RY = 8.07


def fig_vor_junction_cutoff():
    """The junction's cutoff, from its own run (:data:`_JUNCTION_CUTS`):
    left, the pairs the optical calculation computes up to each cutoff --
    its time; right, how much of the polarizability the cutoff leaves out,
    static and at two lasers, on a log axis."""
    rows = _JUNCTION_CUTS
    full = rows[-1]
    cut = np.array([r[0] for r in rows])
    pairs = np.array([r[1] for r in rows]) / 1e6
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.6))
    left.plot(cut, pairs, "o-", color=INK, lw=2, ms=4)
    for at, there in ((10.0, (0.8, 1.45)), (20.0, (6.5, 2.3))):
        i = list(cut).index(at)
        left.annotate(f"{at:g} eV: {pairs[i] / pairs[-1]:.0%} of the pairs,\n"
                      f"about {_JUNCTION_HOURS_AT_3RY * pairs[i] / pairs[-1]:.1f} h",
                      xy=(at, pairs[i]), xytext=there,
                      fontsize=7.6, color=INK,
                      arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    left.annotate(f"3 Ry: {pairs[-1]:.2f} million,\n"
                  f"{_JUNCTION_HOURS_AT_3RY:.1f} h measured",
                  xy=(cut[-1], pairs[-1]), xytext=(17, 3.0), fontsize=7.6,
                  color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    left.set_xlabel("the cutoff (eV)")
    left.set_ylabel("pairs computed (millions)")
    left.set_title("What it costs: pairs, so time", loc="left")
    left.set_xlim(0, 43); left.set_ylim(0, 3.6)
    names = ((2, "static", C[0]), (3, "at 633 nm", C[1]),
             (4, "at 785 nm", C[2]))
    for k, name, colour in names:
        xs = [r[0] for r in rows[:-1] if r[k] is not None]
        ys = [abs(r[k] - full[k]) for r in rows[:-1] if r[k] is not None]
        right.plot(xs, ys, "o-", color=colour, lw=2, ms=4, label=name)
    right.legend(loc="lower left", frameon=False, fontsize=8)
    i10 = list(cut).index(10.0)
    right.annotate("above ~6 eV the three lie on one\nanother: 10 eV leaves out about\n"
                   "285 Å³ at every laser -- 0.12 %\nof the static α, 4.3 % of the\n"
                   "net at 633 nm",
                   xy=(10, abs(rows[i10][2] - full[2])), xytext=(14, 330),
                   va="bottom",
                   fontsize=7.6, color=INK,
                   arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    right.set_yscale("log")
    right.set_xlabel("the cutoff (eV)")
    right.set_ylabel("α the cutoff leaves out (Å³)")
    right.set_title("What it leaves out", loc="left")
    right.set_xlim(0, 43)
    fig.suptitle("A 312-atom gold–BDT–gold junction's equilibrium point, "
                 "the spectrum cut at each energy", x=0.01, ha="left",
                 fontsize=10.5)
    fig.tight_layout()
    save(fig, "junction-cutoff.svg", chapter=VOR)


# ---------------------------------------------------------------------- #
#  normal-modes.md § 3.2a: another isotope, the same force constants     #
# ---------------------------------------------------------------------- #
def fig_nm_frequency_against_reduced_mass():
    """`normal-modes.md` § 3.2a: another isotope changes the masses and
    nothing else.  Left, the closed form a bond's frequency follows,
    nu'/nu = (mu'/mu)^-1/2, with the section's H2, HD and D2 (closed form,
    the two masses alone) and two pairs from the carried runs: methanol's
    O-H stretch made O-D (its pair's reduced mass, the hydroxyl H a
    deuterium) and the SIESTA CO2 with both oxygens 18O (the carbon held,
    so every mode is the oxygens' alone).  Right, every mode of the
    carried methanol with that one H made a D, each matched to its partner
    by the overlap of the two patterns (mass-weighted), against the
    hydroxyl H's share of the mode's motion: a mode moves as far as that
    atom takes part in it -- the dashed line the estimate from the mode's
    own pattern at the new masses, 1/sqrt(1 + p (m_D/m_H - 1)).  From the
    carried runs, read through `molbuilder.postprocess`."""
    from scipy.optimize import linear_sum_assignment
    from molbuilder.postprocess import vibration
    m_d = 2.01410177812                    # the deuterium atom, amu (NIST)
    o18 = 17.99915961286                   # the 18O atom, amu (NIST)

    def mu(a, b):
        return a * b / (a + b)

    meth = vibration(carried_run("methanol"))
    co2 = vibration(carried_run("CO2"))
    deut = meth.with_masses({5: m_d})      # atom index 5, the hydroxyl H
    heavy = co2.with_masses({0: o18, 1: o18})
    m_h = float(meth.masses_amu[5])        # the result's H: 1.008
    m_o = float(meth.masses_amu[1])
    m_oc = float(co2.masses_amu[0])

    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.6),
                               gridspec_kw={"wspace": 0.32,
                                            "width_ratios": [1.0, 1.1]})
    x = np.linspace(0.95, 2.15, 300)
    a.plot(x, x ** -0.5, color=INK, lw=1.6)
    a.text(0.98, 0.40, r"$\tilde\nu'/\tilde\nu = (\mu'/\mu)^{-1/2}$",
           transform=a.transAxes, ha="right", va="top", color=INK)
    h2 = mu(m_h, m_h)
    for (xx, yy), lab in (((mu(m_h, m_d) / h2, math.sqrt(h2 / mu(m_h, m_d))),
                           "HD"),
                          ((mu(m_d, m_d) / h2, math.sqrt(h2 / mu(m_d, m_d))),
                           r"D$_2$")):
        a.plot(xx, yy, "o", color=C[0], ms=7, mfc="white", mew=1.8)
        a.annotate(f"H$_2$ → {lab}\n(closed form)", (xx, yy),
                   textcoords="offset points", xytext=(8, 2), fontsize=8,
                   color=C[0])
    oh = max(meth.modes, key=lambda m: m.motion_share[5]).frequency_cm1
    od = max((m for m in deut.modes if 2000 < m.frequency_cm1 < 3000),
             key=lambda m: m.motion_share[5]).frequency_cm1
    xx = mu(m_o, m_d) / mu(m_o, m_h)
    a.plot(xx, od / oh, "s", color=C[1], ms=7)
    a.annotate(f"the carried methanol, O–H → O–D:\n"
               f"{oh:.2f} → {od:.2f} cm⁻¹",
               (xx, od / oh), textcoords="offset points", xytext=(-150, -30),
               fontsize=8, color=C[1])
    ratios = [h.frequency_cm1 / c.frequency_cm1
              for h, c in zip(heavy.modes, co2.modes)]
    xx = o18 / m_oc
    a.plot([xx] * len(ratios), ratios, "D", color=C[2], ms=6)
    a.annotate(f"the carried CO$_2$, both O as $^{{18}}$O\n"
               f"(carbon held): all {len(ratios)} modes × {ratios[0]:.7f}",
               (xx, ratios[0]), textcoords="offset points", xytext=(10, 4),
               fontsize=8, color=C[2])
    a.set_xlabel(r"$\mu'/\mu$, the reduced mass's ratio")
    a.set_ylabel(r"$\tilde\nu'/\tilde\nu$, the frequency's ratio")
    a.set_title("One bond, heavier atoms: slower by $1/\\sqrt{\\mu}$",
                loc="left")
    a.set_xlim(0.95, 2.15)
    a.set_ylim(0.66, 1.02)

    # Right: every methanol mode, matched across the masses by overlap.
    m0 = np.asarray(meth.masses_amu, dtype=float)
    m1 = np.asarray(deut.masses_amu, dtype=float)
    e0 = np.array([(np.sqrt(m0)[:, None]
                    * m.eigenvector_canonical_over_atoms_per_amu12).ravel()
                   for m in meth.modes])
    e1 = np.array([(np.sqrt(m1)[:, None]
                    * m.eigenvector_canonical_over_atoms_per_amu12).ravel()
                   for m in deut.modes])
    rows, cols = linear_sum_assignment(-np.abs(e0 @ e1.T))
    p = np.linspace(0, 1, 200)
    b.plot(p, 1 / np.sqrt(1 + p * (m_d / m_h - 1)), color=INK, lw=1.2,
           ls="--", label="estimate from the mode's own pattern")
    for i, j in zip(rows, cols):
        share = float(meth.modes[i].motion_share[5])
        ratio = deut.modes[j].frequency_cm1 / meth.modes[i].frequency_cm1
        b.plot(share, ratio, "o", color=C[4], ms=6)
        if share > 0.2 or i == 2:
            b.annotate(f"{meth.modes[i].frequency_cm1:.0f} → "
                       f"{deut.modes[j].frequency_cm1:.0f}",
                       (share, ratio), textcoords="offset points",
                       xytext=(6, 4), fontsize=7.6, color=C[4])
    b.plot([], [], "o", color=C[4],
           label="each mode: CH$_3$OH → CH$_3$OD (cm⁻¹)")
    b.set_xlabel("the hydroxyl H's share of the mode's motion")
    b.set_ylabel(r"$\tilde\nu(\mathrm{CH_3OD})/\tilde\nu(\mathrm{CH_3OH})$")
    b.set_title("Every mode of the carried methanol", loc="left")
    b.legend(frameon=False, loc="lower left", fontsize=7.6)
    b.set_xlim(-0.03, 1.05)
    b.set_ylim(0.66, 1.03)
    save(fig, "frequency-against-reduced-mass.svg", chapter=NM)


def _morse(x, depth, width, rest):
    """A Morse curve D (1 - e^{-a (x - x0)})^2 and its slope -- the
    schematic's two energy surfaces."""
    e = np.exp(-width * (x - rest))
    energy = depth * (1.0 - e) ** 2
    slope = 2.0 * depth * width * e * (1.0 - e)
    return energy, slope


def fig_rs_two_surfaces():
    """The relaxation's settings and the vibration's as two energy
    surfaces along one contact coordinate (relaxation-to-spectrum.md § 4):
    the carried geometry is A's rest; under B it shows a force, B's slope
    there, and B's own rest lies elsewhere.  Two Morse curves with
    illustrative parameters -- a schematic, not the junction's numbers,
    and the figure says so."""
    a_par, b_par = (1.0, 1.6, 0.0), (0.92, 1.5, 0.16)
    x = np.linspace(-0.55, 1.35, 400)
    ea, _ = _morse(x, *a_par)
    eb, _ = _morse(x, *b_par)
    e_b_here, slope_b = (v.item() for v in _morse(np.array(0.0), *b_par))
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(x, ea, color=C[0], lw=2)
    ax.plot(x, eb, color=C[1], lw=2)
    t = np.linspace(-0.22, 0.22, 2)
    ax.plot(t, e_b_here + slope_b * t, color=INK, lw=1.1, ls="--")
    ax.axvline(0.0, color=INK, lw=0.8, ls=":")
    ax.axvline(b_par[2], color=INK, lw=0.8, ls=":")
    ax.plot([0.0], [0.0], "o", color=C[0], ms=8, mec="white", mew=2)
    ax.plot([0.0], [e_b_here], "o", color=C[1], ms=8, mec="white", mew=2)
    ax.plot([b_par[2]], [0.0], "o", color=C[1], ms=8, mec=C[1], mew=1.5,
            mfc="white")
    arrow = dict(arrowstyle="-", color=INK, lw=0.8)
    ax.annotate("A's rest: the carried\ngeometry, frame 0",
                xy=(0.0, 0.0), xytext=(-0.52, -0.19), fontsize=8.4,
                color=INK, va="center", arrowprops=arrow)
    ax.annotate("B's rest: where relaxing under B\nwould move the geometry",
                xy=(b_par[2], 0.0), xytext=(0.34, -0.19), fontsize=8.4,
                color=INK, va="center", arrowprops=arrow)
    ax.annotate("under B the carried geometry shows a force:\n"
                "B's slope there (dashed)",
                xy=(0.0, e_b_here), xytext=(-0.12, 1.02), fontsize=8.4,
                color=INK, va="center", arrowprops=arrow)
    ax.text(1.35, 0.86, "A — the relaxation's settings", color=INK,
            fontsize=8.8, ha="right", va="bottom")
    ax.text(1.35, 0.30, "B — the vibration's settings", color=INK,
            fontsize=8.8, ha="right", va="top")
    ax.set_xlim(-0.55, 1.35)
    ax.set_ylim(-0.32, 1.15)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("position along one contact coordinate (schematic)")
    ax.set_ylabel("energy (schematic)")
    ax.set_title("One geometry, two settings — Morse curves with "
                 "illustrative parameters, not the junction's", loc="left")
    save(fig, "two-surfaces.svg", chapter=RS)


def _spread_sensitivity(wavenumber_cm1, temperature_k):
    """-d ln(sigma) / d ln(omega) of a mode's thermal spread
    sigma = Q_zp sqrt(coth(h c nu / 2 k T)), Q_zp = sqrt(hbar / 2 omega):
    (1 + 2x / sinh 2x) / 2 with x = h c nu / 2 k T -- 1/2 where the zero
    point rules, 1 where the temperature does."""
    from scipy import constants
    x = (constants.h * constants.c * 100.0 * np.asarray(wavenumber_cm1)
         / (2.0 * constants.k * temperature_k))
    return 0.5 * (1.0 + 2.0 * x / np.sinh(2.0 * x))


def fig_rs_spread_sensitivity(temperature_k: float = 300.0):
    """How a frequency error carries into a frame set's spread along that
    mode (relaxation-to-spectrum.md § 8): the closed form, checked here
    against molbuilder's own oscillator (`oscillator.
    zero_point_amplitude_amu12_ang`, ``thermal_spread_amu12_ang``) at five
    frequencies across the axis before it is drawn."""
    from molbuilder import oscillator
    nu = np.geomspace(20.0, 4000.0, 400)
    s = _spread_sensitivity(nu, temperature_k)

    def spread(wavenumber):
        q = oscillator.zero_point_amplitude_amu12_ang(wavenumber)
        return oscillator.thermal_spread_amu12_ang(q, wavenumber,
                                                   temperature_k)

    for at in (35.0, 150.0, 327.0, 1530.0, 3100.0):
        h = 1e-5
        numeric = -(math.log(spread(at * (1 + h))) -
                    math.log(spread(at * (1 - h)))) / (
                        math.log(1 + h) - math.log(1 - h))
        assert abs(numeric - _spread_sensitivity(at, temperature_k)) < 1e-6
    contact, change = 327.0, 0.11
    wider = spread(contact * (1 - change)) / spread(contact)
    narrower = spread(contact * (1 + change)) / spread(contact)
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ax.axvspan(20.0, 150.0, color="#e5e7eb", lw=0)
    ax.axhline(1.0, color=INK, lw=0.8, ls=":")
    ax.axhline(0.5, color=INK, lw=0.8, ls=":")
    ax.plot(nu, s, color=C[0], lw=2)
    s_contact = float(_spread_sensitivity(contact, temperature_k))
    ax.plot([contact], [s_contact], "o", color=C[0], ms=8, mec="white",
            mew=2)
    ax.annotate(f"the contact mode, {contact:.0f} cm⁻¹: −{change * 100:.0f} % "
                f"/ +{change * 100:.0f} % in frequency\nmoves its frames' "
                f"spread ×{wider:.2f} / ×{narrower:.2f}",
                xy=(contact, s_contact), xytext=(560.0, 0.86), fontsize=8.4,
                color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.text(4000.0, 1.0, "classical limit: σ ∝ 1/ω", ha="right",
            va="bottom", fontsize=8.4, color=INK)
    ax.text(4000.0, 0.49, "zero-point limit: σ ∝ 1/√ω", ha="right",
            va="top", fontsize=8.4, color=INK)
    ax.text(24.0, 0.56, "below 150 cm⁻¹:\nthe estimate says\nlittle (§ 5.2)",
            ha="left", va="bottom", fontsize=8.0, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(20.0, 4000.0)
    ax.set_ylim(0.4, 1.08)
    ax.set_xlabel("the mode's frequency (cm⁻¹)")
    ax.set_ylabel("−d ln σ / d ln ω")
    ax.set_title(f"How a frequency error moves the frames' spread, "
                 f"{temperature_k:.0f} K", loc="left")
    save(fig, "spread-sensitivity.svg", chapter=RS)


if __name__ == "__main__":
    fig_states()
    fig_mehler()
    fig_inverse_transform()
    fig_draws()
    fig_snapshot_cloud()
    fig_mirror()
    fig_lists()
    fig_steps_on_a_list()
    fig_worked_frames()
    fig_order_of_events()
    fig_bond_check()
    fig_gauss_hermite()
    fig_probe_reweighted()
    fig_nm_frequency_against_reduced_mass()
    fig_vor_step_errors()
    fig_vor_co2_strengths()
    fig_vor_pair_weight()
    fig_vor_junction_cutoff()
    fig_rs_two_surfaces()
    fig_rs_spread_sensitivity()
    print("wrote", sorted(str(p.relative_to(OUT)) for p in OUT.glob("*/*.svg")
                          if p.parent.name in (VA, NM, VOR, RS)))
