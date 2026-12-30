import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # A transport junction by hand

    **How does a molecule between two electrodes turn a voltage difference into a current?** The electrodes supply and collect electrons. The molecule and its contacts determine which energies transmit. Applying a voltage changes which states the leads fill and can also change the device itself.

    | Question | What we calculate |
    |---|---|
    | How do two infinite electrodes affect a finite device? | Lead self-energies $\Sigma_L,\Sigma_R$ at the contacts |
    | What charge settles in the open device? | The Green's function $G$ and density $\rho$, solved together with the Hamiltonian $H[\rho]$ |
    | How readily do electrons cross at each energy? | The transmission $T(E,V)$ |
    | What current flows? | A sum over energies weighted by transmission and the difference in lead occupations |

    **Workflow.** Periodic leads $(H_{00},H_{01})$ → surface Green’s functions → contact self-energies → self-consistent device $(H,\rho,G)$ at each bias → transmission $T(E,V)$ → integrated current $I(V)$.

    **Part I** develops this framework as a continuous reading section. **Part II** applies it to a four-site junction in five experiments. **Part III** traces the same quantities through the files of an existing SIESTA calculation.

    The model describes coherent, elastic transport. Its basis has one orbital per site and no overlap between sites. A charge-dependent on-site energy supplies a simple mean field. These choices let us inspect every matrix and compare several numerical results with analytical predictions.

    ### Before you start

    You will use matrix multiplication and inversion, complex numbers, basic orbital energies, and simple numerical integration. Part I introduces the transport concepts. Part II uses Python and NumPy.

    | Term | What it tells you |
    |---|---|
    | Hamiltonian $H$ | The energy on each site and the hopping between sites, in eV. |
    | Green’s function $G$ | How a disturbance at one site affects another at energy $E$. Its complex value encodes amplitude and phase. |
    | Self-energy $\Sigma$ | The boundary correction that replaces a semi-infinite lead and accounts for electrons escaping into it. |
    | Broadening $\Gamma$ | An energy scale in eV for how strongly a lead exchanges electrons with the device. |
    | Density matrix $\rho$ | In this orthogonal model, the diagonal gives site populations. A nonorthogonal basis requires the overlap matrix to assign populations, as in the Mulliken calculation in Part III. |
    | Fermi occupation $f$ | The probability that the lead fills a state at energy $E$. Its chemical potential $\mu$ is the energy where that probability is one half. |

    The positive imaginary energy $\eta$ selects the retarded response, appropriate to outgoing waves. At finite value it also introduces numerical broadening.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part I · From electrodes to current
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1. Draw the boundary around the device

    **Question.** Which sites do we keep in the device?

    The two contact sites are part of this four-site device. Each lead continues beyond its contact into a periodic chain; its semi-infinite remainder is represented by a self-energy at that boundary.

    The plot below draws the site and bond layout from the site numbers used in the model.
    """)


@app.cell
def _():
    # Cell tags: diagram-source, plot
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    # Positions are site indices, not physical distances.
    _fig, _ax = plt.subplots(figsize=(8.7,2.75),layout='constrained')
    _ax.set(xlim=(-2.4,5.4),ylim=(-1.10,1.25))
    _ax.axis('off')
    _ax.add_patch(FancyBboxPatch((-.48,-.69),3.96,1.66,boxstyle='round,pad=0.04',
        facecolor='#edf5fc',edgecolor='#27709d',linestyle='--',linewidth=1.4))
    _ax.text(1.5,.73,'Four-site device',ha='center',color='#174b6c',weight='bold',fontsize=13)
    for _a,_b,_label in [(-1,0,r'$H_{01}$'),(0,1,r'$t_c$'),(1,2,r'$t_{\rm mol}$'),(2,3,r'$t_c$'),(3,4,r'$H_{01}$')]:
        _ax.plot([_a,_b],[0,0],color='#637c91',lw=2,zorder=1)
        # A light label background keeps the crossing bonds legible.
        _ax.text((_a + _b) / 2, .21, _label, ha='center', fontsize=11, zorder=4,
                 bbox=dict(facecolor='white', edgecolor='none', boxstyle='round,pad=.12'))
    for _x,_label in [(-1,'−1'),(0,'0'),(1,'1'),(2,'2'),(3,'3'),(4,'4')]:
        _color=('#27709d' if _x in (0,3) else '#137560') if 0<=_x<=3 else '#667784'
        _ax.scatter(_x,0,s=610,color=_color,edgecolor='white',linewidth=1.2,zorder=2)
        _ax.text(_x,0,_label,ha='center',va='center',color='white',weight='bold',zorder=3)
    for _x,_d,_side in [(0,-1,'L'),(3,1,'R')]:
        _outside=_x+_d
        _ax.plot([_outside+.2*_d,_outside+1.05*_d],[0,0],ls=':',color='#637c91',lw=2)
        _ax.text(_outside+.35*_d,.7,_side+' lead',ha='center',fontsize=12,weight='bold')
        _ax.text(_outside+.32*_d,-.42,'continues to '+('−∞' if _d<0 else '+∞'),ha='center',fontsize=10)
        _ax.annotate(r'$\Sigma_'+_side+r'$ acts here',xy=(_x,-.15),xytext=(_x,-.51),
                     ha='center',va='top',fontsize=10,arrowprops=dict(arrowstyle='->',color='#27709d'))
    _ax.text(1.5,-.96,'Sites 0 and 3 are contacts. Sites 1 and 2 form the molecule.',
             ha='center',fontsize=10,color='#314354')
    plt.show()
    return (plt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Here $H_{00}$ is a lead cell's on-site block and $H_{01}$ couples neighboring lead cells. The contact hoppings are $t_c$; the molecule's internal hopping is $t_{\mathrm{mol}}$. The self-energies act on device sites 0 and 3, and the transmission uses the corresponding Green-function element $G_{03}$.

    **Model at a glance.** In the ordered basis $(0,1,2,3)$, the diagonal of $H_C$ is $(\varepsilon_{\rm lead},\varepsilon_1,\varepsilon_2,\varepsilon_{\rm lead})$ plus the bias ramp, where $\varepsilon_{1,2}$ are the molecule sites' charge-dependent levels (§ 4). Its only off-diagonal entries are the real, symmetric nearest-neighbor hoppings $(t_c,t_{\rm mol},t_c)$. The leads have on-site energy $H_{00}$ and hopping $H_{01}$. Each site has one orbital and $S=I$. Energies are in eV relative to the zero-bias reservoir Fermi energy, $E_F=0$. The model is spin degenerate. Its density and current sum both spins, and its transmission is per spin.

    **Symbols used throughout.** $H$ is the Hamiltonian, $S$ the orbital-overlap matrix, and $G$ the retarded Green's function. $\Sigma_{L/R}$ describes each eliminated lead's effect on the device; $\Gamma_{L/R}=i(\Sigma_{L/R}-\Sigma_{L/R}^\dagger)$ is its broadening. $E_F$ is the lead Fermi energy, $\mu_{L/R}$ are the lead chemical potentials, and $\eta>0$ is the numerical imaginary part selecting the retarded solution (and, at finite value, adding numerical broadening).

    In this particular one-dimensional model, one orbital in each monoatomic lead cell gives one propagating channel per lead within its band. A multi-orbital lead can have several channels; its total transmission can then exceed 1.

    **Check.** Experiment A uses the lead cells outside sites 0 and 3 to build the two boundary corrections.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2. Replace the infinite leads with boundary terms

    **Question.** How can the finite device retain the effect of the infinite leads?

    A junction has no edge: the leads run to $\pm\infty$. Split the Hamiltonian into the left lead L, the device C and the right lead R; the device couples to each lead only at its surface. The device's block of the full Green's function $G(z) = (zS - H)^{-1}$, with $z = E + i\eta$, is then exactly

    $$G_C(z) = \left[\,z S_C - H_C - \Sigma_L(z) - \Sigma_R(z)\,\right]^{-1}, \qquad \Sigma_L(z) = (zS_{CL} - H_{CL})\, g_L(z)\, (zS_{LC} - H_{LC}),$$

    where $g_L$ is the **surface Green's function** of the half-infinite lead alone — no approximation, only the leads' infinite blocks eliminated (Datta 1995, chapter 3). Two numbers carry everything a lead does to the device:

    - $\mathrm{Re}\,\Sigma$ **shifts** the device's levels: the lead pulls on them;
    - $\Gamma = i(\Sigma - \Sigma^\dagger) = -2\,\mathrm{Im}\,\Sigma$ **broadens** them: an electron on the device leaks into the lead at the rate $\Gamma/\hbar$, so a level lives $\tau = \hbar/\Gamma$ and becomes a resonance of width $\Gamma$.

    A positive imaginary energy selects the retarded response, appropriate for waves leaving the device. We compute the lead self-energies and the device Green’s function with separate imaginary energies. The equations above show the shared-$z$ derivation. Section 4, on charge, explains how the two numerical inputs enter the calculation.

    The contact sites belong to the device. The eliminated leads begin one site farther out. With zero overlap across the boundary, $\Sigma = H_{01}\,g_s\,H_{10}$ acts on the corresponding contact site alone. The remaining question is how to find the surface response $g_s$.

    **Check.** Experiment A computes the boundary response and compares it with an independent analytical solution.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3. Find which energies the leads can carry

    **Question.** At which energies can an electrode supply or collect electrons?

    A one-orbital chain — on-site $\varepsilon$, hopping $t$ — has one band, $E(k) = \varepsilon + 2t\cos k$, from $\varepsilon - 2|t|$ to $\varepsilon + 2|t|$: here −4 to +4 eV. Its half-infinite surface Green's function solves $g_s = 1/(z - \varepsilon - t^2 g_s)$ — the surface sees the same half-chain behind its neighbour — so

    $$g_s(z) = \frac{(z - \varepsilon) - \sqrt{(z-\varepsilon)^2 - 4t^2}}{2t^2},$$

    taking the retarded root with $\mathrm{Im}\,g_s \le 0$. In this section $\eta$ is the lead's imaginary energy, $\eta_{\mathrm{lead}}$ in the setup cell. Inside the band, as $\eta \to 0$:

    $$\Sigma = t^2 g_s = \tfrac12 (E - \varepsilon) - \tfrac{i}{2}\sqrt{4t^2 - (E-\varepsilon)^2}, \qquad \Gamma(E) = \sqrt{4t^2 - (E-\varepsilon)^2}, \qquad \mathrm{Re}\,\Sigma = \tfrac12 (E - \varepsilon);$$

    outside the band, the ideal $\eta \to 0$ limit has real $g_s$ and zero physical lead broadening: the ideal lead has no propagating states there. At finite $\eta$, the computed self-energy has small imaginary tails outside the band. Those tails are introduced by the numerical broadening; they are not physical lead states.

    **Why Lopez Sancho converges.** Each doubling represents a length twice as large as the previous one: after $n$ iterations, the surface has incorporated about $2^n$ cells. Initially the renormalized coupling can grow as more of the lead is folded in. Once the represented length exceeds the propagation/attenuation length set by $\eta$, the remaining coupling decays rapidly. At the band centre, $v = |dE/dk| = 2|t| = 4$ eV × cell, so for $\eta=1$ meV the attenuation length is about $v/\eta=4000$ cells ($\log_2 4000 \approx 12$); a few further doublings bring the residual below the stopping threshold, consistent with the 17 iterations printed in Experiment A. A real lead has many orbitals per cell and no closed form; the doubling is the same, which is why TranSIESTA runs it (`m_ts_electrode.F90`).

    Experiment A checks the doubling against the closed form at the same $z$, then checks the ideal-limit $\Gamma$ inside and outside the band and $\mathrm{Re}\,\Sigma$ inside it, allowing for the finite-$\eta$ tails.

    Once we know the two surface responses, we can calculate how electrons from each lead populate the device.

    **Check.** Experiment A plots the broadening in eV against energy and checks the band limits.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4. Solve for the charge on the open device

    **Question.** How much charge settles on the device when each lead fills it separately?

    With two leads at two chemical potentials there is no single Fermi level to fill the device to. Each lead fills the states it **injects** into the device — the part of the spectral function that lead feeds — at its own Fermi function:

    $$\rho = \frac{2}{2\pi}\int \left[\, G\,\Gamma_L\, G^\dagger f(E - \mu_L) + G\,\Gamma_R\, G^\dagger f(E - \mu_R) \,\right] dE \quad\text{(2 for spin)},$$

    the formula the self-consistent cycle below iterates (Datta 1995, chapter 8). At 0 V, $\mu_L = \mu_R$, and this continuum-injection density is close to the equilibrium density $-\tfrac{1}{\pi}\int \mathrm{Im}\,G\, f\, dE$ (per spin, times 2), but need not include every bound-state contribution.

    **What the two broadenings do.** The lead self-energies may be evaluated with their own imaginary energy $\eta_{\mathrm{lead}}$. The resulting $\Gamma_{L,R}=i(\Sigma_{L,R}-\Sigma_{L,R}^\dagger)$ enter the injection terms above. Independently, $\eta_{\mathrm{device}}$ enters the device Green’s function. Both default to 1 meV for this example. You can vary them independently in the setup cell. Raising $\eta_{\mathrm{lead}}$ smooths the lead spectrum and increases numerical tails outside its bands, changing $\Gamma_{L,R}$. Raising $\eta_{\mathrm{device}}$ increases the explicit loss in the device Green’s function, broadens resonances and can reduce their transmission peaks.

    **What the identity checks.** For an overlap matrix $S$, the retarded function and its spectral identity are

    $$G = [(E+i\eta_{\mathrm{device}})S-H-\Sigma_L-\Sigma_R]^{-1},$$

    $$i(G - G^\dagger) = G\,\Gamma_L\,G^\dagger + G\,\Gamma_R\,G^\dagger + 2\eta_{\mathrm{device}}\,G S G^\dagger.$$

    In this notebook $S=I$, so the last term is $2\eta_{\mathrm{device}}GG^\dagger$. The first two terms give the spectral weight supplied by the leads. The last term gives the weight associated with the explicit loss in the device Green’s function. The two-lead density integral includes the first two terms.

    **What happens to bound states.**

    **Ideal lead limit ($\eta_{\mathrm{lead}}\to0$).** For a bound state outside both lead bands, the lead broadening vanishes and the continuum formula alone does not determine the bound state's occupation. A separate physical prescription may be needed.

    **Finite lead broadening.** A nonzero $\eta_{\mathrm{lead}}$ gives $\Gamma_{L,R}$ small numerical tails outside the bands. These tails enter the lead terms even where the ideal continuum has no states. Experiment B checks the spectral identity and measures the separate contribution from $\eta_{\mathrm{device}}$.

    **The self-consistent cycle** is a mean field: each molecule site's level follows its electrons, $\varepsilon_i = \varepsilon_{\mathrm{mol}} + U(n_i - n_{\mathrm{ref}})$. The toy coefficient $U$, in eV per electron, gives a simple charge-dependent mean field inspired by self-consistent electronic potentials. It sets the response of this model and has no quantitative correspondence to DFT’s Hartree and exchange–correlation terms. Under bias the electrons' potential energy falls across the device, from $+eV/2$ at the left lead ($\mu_L = +eV/2$) to $-eV/2$ at the right, so the electrostatic potential rises the other way — here a straight line, an empty gap's; TranSIESTA solves Poisson's equation with the device's own charge in it.

    The resulting Hamiltonian describes the device at this bias. Together with the lead self-energies, it gives the Green’s function we use to find the transmission.

    **Check.** Experiments B and C solve for the charge at equilibrium and under bias.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5. Find how easily electrons cross at each energy

    **Question.** Given the open device at one bias, what fraction of incoming flux gets through?

    The device Green’s function carries amplitude between contacts. The two broadenings quantify how strongly the contacts inject and collect electrons. Caroli’s formula combines them to give a dimensionless transmission at energy $E$ in eV:

    $$T(E) = \mathrm{Tr}\left[\,\Gamma_L\, G\, \Gamma_R\, G^\dagger\,\right],$$

    Caroli *et al.* (1971); with one orbital on each surface site it is $\Gamma_L \Gamma_R\, |G_{03}|^2$, implemented by `transmission`. In this model, each monoatomic one-orbital lead has **one propagating channel** — one wave in each direction at each energy of its band — so $0 \le T \le 1$. A lead with $M$ open channels can have total $T$ up to $M$; TBtrans eigenchannels resolve that total into its channels. One orbital per site does not by itself guarantee one channel in a general device; the one-channel statement follows here from the one-orbital periodic lead.

    The two benchmarks below take the lead's and the device's broadenings equal, $\eta = \eta_{\mathrm{lead}} = \eta_{\mathrm{device}}$; Experiment D skips them otherwise.

    **A perfect chain** — the device made of the lead itself — scatters nothing: $T = 1$ across the band. Only $\eta$'s leak lowers it. A wave's probability decays at the rate $2\eta/\hbar$, so crossing the $N$ device sites at the speed $v = |dE/dk| = \sqrt{4t^2 - (E - \varepsilon)^2}$ (eV × site) the attenuation estimate gives $T \approx e^{-2N\eta/v}$, $1 - T \approx 2N\eta/v$ while that is small: 0.002 for four sites at the band's centre.

    **A resonance.** Hold the molecule by weak bonds $t_w$. Its bonding orbital, at $\varepsilon_{\mathrm{MO}} = \varepsilon_{\mathrm{mol}} - |t_{\mathrm{mol}}|$, lies half on each molecule site; each lead site, with its lead behind it, is the surface of a half-infinite chain, so the orbital sees $\Sigma_{L,R}^{\mathrm{MO}} = \tfrac12 t_w^2\, g_s$, and its own broadening from each lead is $\gamma_{L,R} = -2\,\mathrm{Im}\,\Sigma_{L,R}^{\mathrm{MO}}$ — written $\gamma$, not $\Gamma$: it is the orbital's, while $\Gamma_{L,R}$ above are the surface sites'. Near it the transmission is a **Breit–Wigner line**:

    $$T(E) \approx \frac{\gamma_L \gamma_R}{(E - \tilde\varepsilon)^2 + \left(\tfrac{\gamma_L + \gamma_R + 2\eta}{2}\right)^2}, \qquad \tilde\varepsilon = \varepsilon_{\mathrm{MO}} + t_w^2\, \mathrm{Re}\, g_s, \qquad \gamma = \gamma_L + \gamma_R = -2\, t_w^2\, \mathrm{Im}\, g_s,$$

    peaked at the shifted level, of height $4\gamma_L\gamma_R/(\gamma + 2\eta)^2$ — $\left(\gamma/(\gamma + 2\eta)\right)^2$ here, where the two leads hold the orbital alike, and 1 only for alike couplings as $\eta \to 0$ — and full width $\gamma + 2\eta$; the level lives $\tau = \hbar/\gamma$ on the molecule. The model's own couplings are not weak ($t_c$ = −1 eV against the lead's 2 eV), which is why its resonances in Experiment D are broad and overlap.

    Experiment D checks the channel bound, the perfect chain, and the weak-contact resonance. The peak is held to the shifted level within 3 % of the width: the shift is 6 % of it here, and what else moves the peak — the antibonding orbital's tail, $\eta$ — moves it 0.7 % here, 2.6 % at $\eta$ = 0.1 eV. $\eta$ is 2 % of the width, and the self-energy's change across the line widens it another 1 %, so the height, where $\eta$'s share is 4.5 %, is what tests $\eta$; the width is held to 10 %, room for another model's line (a lead half as wide, `t_lead` −1 eV, adds about 5 %: its self-energy changes faster across the line).

    **Check.** Experiment D compares the result with the perfect-chain and isolated-resonance limits.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6. Weight transmission by the difference in lead occupations

    **Question.** How do the transmissions at individual energies add up to a current?

    **Bias and sign.** We define $V=(\mu_L-\mu_R)/e$ with $e>0$, so positive $V$ raises the left reservoir’s electron chemical potential. In eV the device’s electron potential-energy ramp is numerically $(V/2,V/6,-V/6,-V/2)$. With the sign used below, $I>0$ reports net electron flow from left to right, multiplied by the positive charge magnitude. Conventional charge current oriented left to right would have the opposite sign.

    **The current in this model.** Each channel carries electrons from L to R at the rate set by $T(E)$ and the difference of the two leads' occupations (Landauer 1957; Büttiker 1986). Meir & Wingreen (1992) derived a more general current expression for interacting regions; under suitable conditions, including proportional lead couplings, it reduces to a Landauer-like form. This notebook computes coherent, elastic transmission for an effective single-particle Hamiltonian. It does not model general many-body interactions or inelastic processes. DFT-NEGF uses an effective mean-field Hamiltonian — each electron moves in the field of the others — and evaluates coherent transport through it.

    For this coherent, elastic, spin-degenerate mean-field model, the Landauer current is

    $$I(V) = \frac{2e}{h} \int T(E, V)\, \left[\, f(E - \mu_L) - f(E - \mu_R) \,\right] dE, \qquad \mu_{L,R} = \pm \tfrac{eV}{2}.$$

    Here the energy integration variable is in eV: a numerical energy increment $dE$ in eV corresponds to $dE$ volts for an electron, since 1 eV is the energy gained across 1 V by charge $e$. Thus $(2e/h)\,dE$ is numerically $G_0 dE$ with $G_0=2e^2/h$, and multiplying conductance by this voltage-equivalent energy gives current. The prefactor is the **conductance quantum** $G_0 = 2e^2/h$ = 77.48 µS = 1/(12.906 kΩ), exact since the SI fixed $e$ and $h$ (2019). The 2 is spin; a spin-polarized calculation sums its two spin channels, each with $e/h$ (`transport.md` § 1.1, step 5).

    **The bias window.** $f_L - f_R$ decays over a scale of a few $kT$ outside the interval between the two chemical potentials. At finite temperature the integral needs that interval and enough room for its thermal tails.

    **Linear response.** In this section, the scalar $G$ denotes conductance. The matrix $G$ in the preceding sections is the Green’s function. As $V \to 0$, $f_L - f_R \to eV\,(-\partial f/\partial E)$, so

    $$G = \lim_{V\to 0} \frac{I}{V} = G_0 \int T(E)\, \left(-\frac{\partial f}{\partial E}\right) dE \;\xrightarrow{\;kT \to 0\;}\; G_0\, T(E_F):$$

    the conductance is the transmission at the Fermi level, smoothed over a few $kT$.

    **The low-bias approximation** takes $T(E, V) \approx T(E, 0)$ inside the window: right while the bias moves no level the window sees — while the potential drop and the charge it moves leave $H$ near its 0 V value — and wrong once a resonance enters the window or the molecule's levels follow one lead (`transport.md` § 1.1 step 5, § 2a.10). The self-consistent point computes $H$ at $V$ and so $T(E, V)$; Experiment E compares the two current estimates at 0.4 V.

    **Check.** Experiment E compares the finite-bias currents and checks the small-bias conductance.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What these checks establish

    The analytical and numerical checks test the solver for the chosen Hamiltonian. A prediction for a real junction also depends on the contact geometry and on how the calculation places molecular levels relative to $E_F$.

    Two experiments illustrate different points. Xiao, Xu and Tao measured $0.011G_0$ for benzenedithiol in their setup. Quek and colleagues studied a different junction, benzenediamine with amine–gold contacts, and showed how corrections to molecular level alignment can improve agreement between calculated and measured conductance. [Xiao, Xu and Tao (2004)](https://doi.org/10.1021/nl035000m). [Quek et al. (2007)](https://doi.org/10.1021/nl072058i).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part II · Follow one junction from input to current

    Run the cells in order with the defaults first. Pause after each experiment to interpret its output.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Experiment A · What energies can the electrodes support?

    Set up the model, then compute the lead self-energy by decimation and compare it with the analytical surface solution. The doubling trace shows how the remaining coupling evolves. Look for the band edges in the broadening plot.
    """)


@app.cell
def _():
    import numpy as np
    np.set_printoptions(precision=4, suppress=True)

    # Illustrative model parameters. Energies and hoppings are in eV.
    eps_lead, t_lead = 0.0, -2.0          # Toy lead on-site energy and hopping
    eps_mol, t_mol, t_c = 1.0, -1.5, -1.0 # the molecule: on-site, internal, to each lead
    U, n_ref = 1.0, 1.0                   # a site's level rises U per electron it gains
    kT = 0.025852  # eV, approximately 300 K
    eta_lead = 1e-3  # eV, used in the lead surface Green’s functions
    eta_device = 1e-3  # eV, used in the device Green’s function
    return (
        U,
        eps_lead,
        eps_mol,
        eta_device,
        eta_lead,
        kT,
        n_ref,
        np,
        t_c,
        t_lead,
        t_mol,
    )


@app.cell
def _(kT, np):
    def f(E, mu):
        """Fermi occupation, evaluated without overflow in either tail."""
        x = (np.asarray(E) - mu) / kT
        out = np.empty_like(x, dtype=float)
        positive = x >= 0
        exp_neg = np.exp(-np.abs(x))
        out[positive] = exp_neg[positive] / (1.0 + exp_neg[positive])
        out[~positive] = 1.0 / (1.0 + exp_neg[~positive])
        return out

    return (f,)


@app.cell
def _(eps_lead, t_lead):
    H00, H01, S00, S01, E_F = eps_lead, t_lead, 1.0, 0.0, 0.0
    print("the lead's .TSHS holds:  H00 =", H00, " H01 =", H01, " S00 =", S00, " S01 =", S01, " E_F =", E_F)
    return E_F, H00, H01, S00, S01


@app.cell
def _(E_F, H00, H01, S00, S01, eta_lead):
    def surface_green(E, mu, show=False):
        """Return the scalar retarded surface response in 1/eV at E and mu in eV."""
        z, h00 = E + 1j * eta_lead, H00 - (E_F - mu) * S00
        a, b = H01 - z * S01, H01 - z * S01
        es = e = z * S00 - h00
        it = 0
        while abs(a) > 1e-12:
            if it >= 200:
                raise RuntimeError(
                    f"surface Green's function did not converge at E={E:g} eV "
                    f"after {it} doubling steps (remaining coupling {abs(a):.2e})"
                )
            g = 1.0 / e
            es, e = es - a * g * b, e - a * g * b - b * g * a
            a, b = a * g * a, b * g * b
            it += 1
            if show:
                print(f"  iteration {it:2d}: coupling still to fold {abs(a):.2e}")
        return 1.0 / es

    return (surface_green,)


@app.cell
def _(H01, surface_green):
    def lead_self_energy(E, mu):
        """Return the scalar contact correction in eV at E and mu in eV."""
        return H01 * surface_green(E, mu) * H01

    return (lead_self_energy,)


@app.cell
def _(lead_self_energy, surface_green):
    print("g_s(0) =", surface_green(0.0, 0.0, show=True))
    for _E in [-3.0, -0.5, 0.0, 1.0, 2.5]:
        _s = lead_self_energy(_E, 0.0)
        print(f"E = {_E:+.1f}:  Sigma = {_s:.4f}   Gamma = i(Sigma - Sigma*) = {(1j*(_s - _s.conjugate())).real:.4f}")


@app.cell
def _(E_F, H00, H01, S00, eta_lead, np):
    # the closed form of a one-orbital lead, at the same z = E + i*eta as the doubling, its chemical potential
    # placed as above (H00 - (E_F - mu) * S00); the retarded root, Im g <= 0
    def surface_green_closed(E, mu=0.0):
        """Return the analytical surface response in 1/eV for E and mu in eV."""
        w = E + 1j * eta_lead - (H00 - (E_F - mu) * S00)
        root = np.sqrt(w * w - 4 * H01 ** 2 + 0j)
        g = (w - root) / (2 * H01 ** 2)
        return g if g.imag <= 0 else (w + root) / (2 * H01 ** 2)

    return (surface_green_closed,)


@app.cell
def _(
    H00,
    H01,
    eta_lead,
    lead_self_energy,
    np,
    plt,
    surface_green,
    surface_green_closed,
):
    # Cell tags: plot
    band_lo, band_hi = H00 - 2 * abs(H01), H00 + 2 * abs(H01)
    _probe = np.linspace(band_lo - 2.0, band_hi + 2.0, 49)
    _reference = np.array([surface_green_closed(e) for e in _probe])
    _decimated = np.array([surface_green(e, 0.0) for e in _probe])
    _gap = np.max(np.abs(_decimated - _reference) / np.abs(_reference))
    print(f"Lopez Sancho against the closed form, {len(_probe)} energies in {_probe[0]:+.0f}..{_probe[-1]:+.0f} eV: "
          f"largest relative difference {_gap:.1e}")
    assert _gap < 1e-6

    _inside = _probe[(_probe > band_lo + 0.5) & (_probe < band_hi - 0.5)]
    _outside = _probe[(_probe < band_lo - 0.5) | (_probe > band_hi + 0.5)]
    _sig_in = np.array([lead_self_energy(e, 0.0) for e in _inside])
    _Gamma_in, _shift_in = -2 * _sig_in.imag, _sig_in.real
    for _e, _s in zip(_inside[::6], _sig_in[::6]):
        print(f"E = {_e:+.2f}:  Re Sigma = {_s.real:+.4f}  ((E - eps)/2 = {(_e - H00) / 2:+.4f});   "
              f"Gamma = {-2 * _s.imag:.4f}  (sqrt(4t^2 - (E - eps)^2) = {np.sqrt(4 * H01**2 - (_e - H00)**2):.4f})")
    assert np.allclose(_Gamma_in, np.sqrt(4 * H01**2 - (_inside - H00)**2), atol=2 * eta_lead)
    assert np.allclose(_shift_in, (_inside - H00) / 2, atol=2 * eta_lead)
    _outside_width = max(-2 * lead_self_energy(e, 0.0).imag for e in _outside)
    assert _outside_width < 2 * eta_lead    # no states in the lead, no broadening
    print(f"outside the band, Gamma below {_outside_width:.1e} eV -- eta_lead's own, no state")

    _fine = np.linspace(band_lo - 1.5, band_hi + 1.5, 600)
    _sig_fine = np.array([lead_self_energy(e, 0.0) for e in _fine])
    plt.figure(figsize=(6.4, 3.2))
    plt.plot(_fine, -2 * _sig_fine.imag, label=r"$\Gamma(E)$")
    plt.plot(_fine, _sig_fine.real, label=r"Re $\Sigma(E)$")
    plt.axvspan(band_lo, band_hi, color="0.92", zorder=0, label="the lead's band")
    plt.xlabel("E (eV)"); plt.ylabel("eV"); plt.legend(); plt.tight_layout(); plt.show()
    return band_hi, band_lo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Read the plot.** Inside the band, $\Gamma(E)$ is appreciable because the lead supports propagating states. Outside, the small finite-$\eta$ tails come from numerical broadening. The comparison at the same complex energy checks the decimation itself.

    Agreement checks decimation for this chain. It cannot establish whether these illustrative parameters describe a real electrode.

    ### Experiment B · How much charge does the open junction hold at equilibrium?

    Start from the charge of a periodic four-site cell. The device solver mixes 50% of the new charge into each update and stops when the largest difference between input and output site populations falls below $10^{-4}$ electrons. After 200 iterations it raises an error with the last residual. Reducing the mixing weight can help when the residual oscillates. Then attach the leads, iterate the device density, and use the spectral identity to account for the difference between the continuum-injection density and the equilibrium spectral integral.
    """)


@app.cell
def _(U, eps_lead, eps_mol, n_ref, np, t_c, t_mol):
    def device_hamiltonian(n, V):
        """Build the 4 × 4 Hamiltonian in eV from two site populations and V in volts."""
        # A voltage difference V in volts corresponds to eV in energy for
        # one elementary charge, so the ramp uses V numerically in eV.
        ramp = np.array([V / 2, V / 6, -V / 6, -V / 2])
        H = np.diag([eps_lead, eps_mol + U * (n[0] - n_ref),
                     eps_mol + U * (n[1] - n_ref), eps_lead] + ramp)
        for i, j, t in [(0, 1, t_c), (1, 2, t_mol), (2, 3, t_c)]:
            H[i, j] = H[j, i] = t
        return H

    return (device_hamiltonian,)


@app.cell
def _(E_F, device_hamiltonian, f, n_ref, np, t_lead):
    rho_seed = np.zeros((4, 4), complex)
    for _k in np.linspace(-np.pi, np.pi, 200, endpoint=False):
        _Hk = device_hamiltonian([n_ref, n_ref], 0.0).astype(complex)
        _Hk[3, 0] += t_lead * np.exp(1j * _k); _Hk[0, 3] += t_lead * np.exp(-1j * _k)
        _w, _v = np.linalg.eigh(_Hk)
        rho_seed += (_v * 2 * f(_w, E_F)) @ _v.conj().T / 200
    rho_seed = rho_seed.real
    print("seed .DM =\n", rho_seed)
    return (rho_seed,)


@app.cell
def _(np):
    E = np.arange(-6.0, 6.0, 0.0005)
    return (E,)


@app.cell
def _(E, lead_self_energy, np):
    def self_energies_on_density_grid(V, energies=E):
        """Return left and right self-energy arrays in eV at bias V in volts."""
        return (np.array([lead_self_energy(e, +V / 2) for e in energies]),
                np.array([lead_self_energy(e, -V / 2) for e in energies]))

    return (self_energies_on_density_grid,)


@app.cell
def _(np):
    def device_green(H, SL, SR, z):
        """Return an (N, 4, 4) Green’s function array in 1/eV.

        H is 4 × 4. SL, SR, and complex energies z are length-N arrays in eV.
        """
        A = np.empty((len(z), 4, 4), dtype=complex)
        A[:] = -H
        A[:, range(4), range(4)] += z[:, None]
        A[:, 0, 0] -= SL
        A[:, 3, 3] -= SR
        return np.linalg.inv(A)

    return (device_green,)


@app.cell
def _(E, device_green, eta_device, f, np):
    def device_density(H, V, SL, SR, energies=E):
        """Return the spin-summed 4 × 4 density matrix in electrons.

        H and the two self-energy arrays are in eV. V is in volts.
        SL and SR must sample the density grid energies.
        """
        G = device_green(H, SL, SR, energies + 1j * eta_device)
        gL, gR = (1j * (SL - SL.conj())).real, (1j * (SR - SR.conj())).real
        cL, cR = G[:, :, 0], G[:, :, 3]
        rho = (np.einsum('ei,ej,e->ij', cL, cL.conj(), gL * f(energies, V / 2))
               + np.einsum('ei,ej,e->ij', cR, cR.conj(), gR * f(energies, -V / 2)))
        return rho * (energies[1] - energies[0]) / np.pi

    return (device_density,)


@app.cell
def _(device_density, device_hamiltonian, np):
    def solve_device_charge(V, n, leads, mix=0.5, tol=1e-4, max_iter=200):
        """Return two site populations, their 4 × 4 H in eV, and the 4 × 4 density.

        V is in volts. The initial n and convergence tolerance are in electrons.
        The two lead self-energy arrays in eV sample the density grid E.
        """
        n = np.asarray(n, dtype=float).copy()
        if n.shape != (2,) or not np.all(np.isfinite(n)):
            raise ValueError("SCF initial charge must contain two finite molecular-site charges")
        if not 0.0 < mix <= 1.0:
            raise ValueError("SCF mixing weight must be in (0, 1]")
        for it in range(1, max_iter + 1):
            rho = device_density(device_hamiltonian(n, V), V, *leads)
            n_out = np.diag(rho).real[1:3]
            residual = np.max(np.abs(n_out - n))
            print(f"  iteration {it}: charges {n} -> {n_out}; max residual {residual:.2e}")
            if residual < tol:
                # Rebuild density with the returned Hamiltonian so H and rho are a
                # self-consistent pair to the requested charge tolerance.
                H = device_hamiltonian(n_out, V)
                return n_out, H, device_density(H, V, *leads)
            n = (1.0 - mix) * n + mix * n_out
        raise RuntimeError(
            f"SCF did not converge at {V:g} V in {max_iter} iterations "
            f"(last max charge residual {residual:.2e}, tolerance {tol:.2e}). "
            "Try a smaller mixing weight, as with TranSIESTA's DM.MixingWeight."
        )

    return (solve_device_charge,)


@app.cell
def _(np, rho_seed, self_energies_on_density_grid, solve_device_charge):
    print("device at 0 V, from the seed:")
    _seed_charge = np.diag(rho_seed)[1:3]
    leads0 = self_energies_on_density_grid(0.0)
    n0, H0, rho0 = solve_device_charge(0.0, _seed_charge, leads0)
    print("H(0 V) -> .TS.HSX =\n", H0)
    print("rho(0 V) -> .TSDE =\n", rho0)
    print("molecule-block levels:", np.linalg.eigvalsh(H0[1:3, 1:3]))
    return H0, leads0, n0, rho0


@app.cell
def _(E, H0, device_density, device_green, eta_device, f, leads0, n_ref, np):
    # the spectral identity at 0 V on the device's own grid E: -2 Im G = G Gamma_L G^+ + G Gamma_R G^+ + 2 eta_device G G^+
    _SL0, _SR0 = leads0
    _Gd = device_green(H0, _SL0, _SR0, E + 1j * eta_device)
    _gL0, _gR0 = -2 * _SL0.imag, -2 * _SR0.imag
    _spectral = -2 * np.einsum('eii->ei', _Gd).imag
    _injected = np.abs(_Gd[:, :, 0]) ** 2 * _gL0[:, None] + np.abs(_Gd[:, :, 3]) ** 2 * _gR0[:, None]
    _absorbed = 2 * eta_device * (np.abs(_Gd) ** 2).sum(2)                 # (G G^+)_ii
    _worst = np.abs(_spectral - _injected - _absorbed).max()
    print(f"largest |A - (injected + absorbed)| over {len(E)} energies and 4 sites: {_worst:.1e} (A reaches {_spectral.max():.1f})")
    assert _worst < 1e-9 * _spectral.max()

    # ...so at 0 V the two-lead density is the equilibrium one less eta_device's share
    _dE = E[1] - E[0]
    _n_two_leads = np.diag(device_density(H0, 0.0, _SL0, _SR0)).real
    _n_equilibrium = 2 / (2 * np.pi) * (_spectral * f(E, 0.0)[:, None]).sum(0) * _dE
    _eta_share = 2 / (2 * np.pi) * (_absorbed * f(E, 0.0)[:, None]).sum(0) * _dE
    print("electrons on each site, equilibrium:", _n_equilibrium.round(4))
    print("                        two leads:  ", _n_two_leads.round(4), "-- less eta_device's share", _eta_share.round(4))
    assert np.allclose(_n_equilibrium - _n_two_leads, _eta_share, atol=1e-9)
    print(f"the molecule holds {_n_two_leads[1:3].sum():.4f} electrons at 0 V ({2 * n_ref:.0f} when each site holds n_ref)")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Read the charge output.** The SCF residual measures how far the input molecular charges are from the charges computed on that iteration. Compare the two equilibrium charge estimates site by site. Their difference isolates the explicit device $\eta$ contribution on this grid.

    The spectral check verifies the finite-broadening identity on the chosen grid. It leaves the occupation of an ideal decoupled bound state undetermined.

    **Grid check.** The density uses a uniform real-energy grid from −6 to 6 eV with 0.5 meV spacing and a rectangle sum. The current uses midpoint energies and the sum $I\approx G_0\Delta E\sum_i T_i(f_{L,i}-f_{R,i})$. Halve the spacing and widen the energy range separately before trusting either integral near a narrow feature. The following comparison holds $H$ fixed to isolate quadrature error. If the charge changes enough to move the molecular levels, repeat the self-consistent solve too.
    """)


@app.cell
def _(H0, device_density, np, rho0, self_energies_on_density_grid):
    for _name, _energies in [
        ("half spacing", np.arange(-6.0, 6.0, 0.00025)),
        ("wider window", np.arange(-8.0, 8.0, 0.0005)),
    ]:
        _leads = self_energies_on_density_grid(0.0, _energies)
        _rho_refined = device_density(H0, 0.0, *_leads, energies=_energies)
        _delta = np.max(np.abs(np.diag(_rho_refined) - np.diag(rho0)))
        print(f"Fixed-H density, {_name}: max site change {_delta:.2e} electrons")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Experiment C · What changes when we apply 0.4 V?

    Shift the two lead chemical potentials to $+0.2$ and $-0.2$ eV, apply the model's voltage ramp, and solve the device again. Compare the iterations starting from the zero-bias density with those starting from the periodic seed.

    At finite bias the off-diagonal density matrix can be complex even for real hoppings. The solver keeps these coherences and uses the real diagonal for the charge update.
    """)


@app.cell
def _(
    H0,
    n0,
    np,
    rho_seed,
    self_energies_on_density_grid,
    solve_device_charge,
):
    _leads04 = self_energies_on_density_grid(0.4)
    print("device at 0.4 V, from the 0 V .TSDE:")
    _n4, H4, _rho4 = solve_device_charge(0.4, n0, _leads04)
    print("device at 0.4 V, from the seed instead:")
    _ = solve_device_charge(0.4, np.diag(rho_seed)[1:3], _leads04)
    print("H(0.4 V) -> v0.4/.TS.HSX =\n", H4)
    print("rho(0.4 V) -> v0.4/.TSDE =\n", _rho4)

    assert np.allclose(_rho4, _rho4.conj().T, atol=1e-12)
    assert np.allclose(np.diag(H4 - H0)[[0, 3]], [0.2, -0.2])
    print("Largest imaginary coherence:", np.max(np.abs(_rho4.imag)))
    return (H4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Read the matrices.** Compare the diagonal of $H$ with its zero-bias counterpart. The contact sites follow the imposed shift. The molecular sites also respond to their new charges.

    The two starts illustrate convergence at the chosen bias. Agreement here cannot establish uniqueness at other biases or parameter values.

    ### Experiment D · Which energies cross the junction?

    Compute $T(E,V)$ from the converged Hamiltonians. First compare the two energy windows and the two biases. Then use a perfect chain and a weak-contact resonance as benchmarks.
    """)


@app.cell
def _(device_green, eta_device, lead_self_energy, np):
    def transmission(Es, H, V):
        """Return dimensionless transmission at each energy in Es (eV).

        H is the 4 × 4 device Hamiltonian in eV and V is the bias in volts.
        """
        SL = np.array([lead_self_energy(e, +V / 2) for e in Es])
        SR = np.array([lead_self_energy(e, -V / 2) for e in Es])
        G = device_green(H, SL, SR, Es + 1j * eta_device)
        gL, gR = (1j * (SL - SL.conj())).real, (1j * (SR - SR.conj())).real
        return gL * gR * np.abs(G[:, 0, 3]) ** 2

    return (transmission,)


@app.cell
def _(H0, H4, np, plt, transmission):
    # Cell tags: plot
    mid = lambda lo, hi, d=0.01: lo + d * (np.arange(round((hi - lo) / d)) + 0.5)
    E_narrow, E_wide = mid(-2, 2), mid(-3, 3)
    T_narrow, T_wide = transmission(E_narrow, H0, 0.0), transmission(E_wide, H0, 0.0)
    print(len(E_narrow), "energies in -2..2,", len(E_wide), "in -3..3; the shared 400 agree to", abs(T_wide[100:500] - T_narrow).max())
    _peaks = [round(float(E_wide[i]), 3) for i in range(1, len(E_wide) - 1) if T_wide[i] > T_wide[i-1] and T_wide[i] > T_wide[i+1]]
    print("resonances in -3..3:", _peaks, "-- the -2..2 window sees only the first")

    plt.plot(E_wide, T_wide, label="T(E, 0 V), window -3..3")
    plt.plot(E_narrow, T_narrow, "--", label="window -2..2")
    plt.plot(E_narrow, transmission(E_narrow, H4, 0.4), ":", label="T(E, 0.4 V)")
    plt.xlabel("E - E_F (eV)"); plt.ylabel("T(E)"); plt.legend(); plt.show()
    return E_narrow, E_wide, T_narrow, T_wide, mid


@app.cell
def _(
    E_wide,
    H00,
    H01,
    H4,
    T_wide,
    band_hi,
    band_lo,
    device_hamiltonian,
    eps_mol,
    eta_device,
    eta_lead,
    mid,
    n_ref,
    np,
    plt,
    surface_green_closed,
    t_mol,
    transmission,
):
    # Cell tags: plot
    # One channel: 0 <= T <= 1 at every energy, at 0 V and at 0.4 V
    for _name, _Ts in (("T(E, 0 V)  ", T_wide), ("T(E, 0.4 V)", transmission(E_wide, H4, 0.4))):
        print(f"{_name} on -3..3 eV: between {_Ts.min():.4f} and {_Ts.max():.4f}")
        assert _Ts.min() >= 0 and _Ts.max() <= 1

    if eta_lead != eta_device:
        print("Matched-broadening chain and resonance benchmarks skipped.")
    else:
        # A perfect chain: every site the lead's, every bond the lead's
        _H_chain = np.diag([H00] * 4) + H01 * (np.eye(4, k=1) + np.eye(4, k=-1))
        # The band, an eighth of it in from each edge
        _in_band = mid(band_lo + abs(H01) / 2, band_hi - abs(H01) / 2, 0.05)
        _T_chain = transmission(_in_band, _H_chain, 0.0)
        # 1 - e^(-2 n eta_device / v), n = 4 sites
        _leak = 1 - np.exp(-2 * 4 * eta_device / np.sqrt(4 * H01**2 - (_in_band - H00)**2))
        print(f"a perfect chain, {_in_band[0]:+.2f}..{_in_band[-1]:+.2f} eV: T between {_T_chain.min():.4f} and "
              f"{_T_chain.max():.4f} -- 1 but for what eta_device absorbs; 1 - T over 1 - e^(-2N eta_device/v) between "
              f"{((1 - _T_chain) / _leak).min():.4f} and {((1 - _T_chain) / _leak).max():.4f}")
        assert np.all(np.abs((1 - _T_chain) / _leak - 1) < 0.02)

        # A resonance: the molecule held by weak bonds t_w, its bonding orbital's line against Breit-Wigner's
        _t_w = -0.3
        # n = n_ref: U adds nothing
        _H_weak = device_hamiltonian([n_ref, n_ref], 0.0)
        _H_weak[0, 1] = _H_weak[1, 0] = _H_weak[2, 3] = _H_weak[3, 2] = _t_w
        _e_mo = eps_mol - abs(t_mol)
        _around = np.arange(_e_mo - 0.5, _e_mo + 0.5, 0.0002)
        _T_weak = transmission(_around, _H_weak, 0.0)
        _peak, _height = _around[_T_weak.argmax()], _T_weak.max()
        _above_half = _around[_T_weak >= _height / 2]
        _width = _above_half[-1] - _above_half[0]
        _g_mo = surface_green_closed(_e_mo)
        _level, _gamma_mo = _e_mo + _t_w**2 * _g_mo.real, -2 * _t_w**2 * _g_mo.imag
        _hbar_eVs = 6.582119569e-16
        print(f"the bonding orbital at {_e_mo:+.3f} eV, held by t_w = {_t_w} eV:")
        print(f"  peak   {_peak:+.4f} eV   (Breit-Wigner: {_level:+.4f})")
        print(f"  height {_height:.4f}      (Breit-Wigner: 4 gamma_L gamma_R / (gamma + 2 eta_device)^2 = {(_gamma_mo / (_gamma_mo + 2 * eta_device))**2:.4f})")
        print(f"  width  {_width:.4f} eV   (Breit-Wigner: gamma + 2 eta_device = {_gamma_mo + 2 * eta_device:.4f})")
        print(f"  its lifetime on the molecule, hbar/gamma = {_hbar_eVs / _gamma_mo * 1e15:.1f} fs")
        assert abs(_peak - _level) < 0.03 * (_gamma_mo + 2 * eta_device)
        # Eta's own effect, 4 eta_device/gamma, is 0.045
        assert abs(_height - (_gamma_mo / (_gamma_mo + 2 * eta_device))**2) < 0.002 + 0.1 * eta_device / _gamma_mo
        # the width: gamma + 2 eta_device within 10 % -- the self-energy's change across the line adds 1 % here, about 5 % for a
        # lead half as wide; the height above is what tests eta_device
        assert abs(_width - (_gamma_mo + 2 * eta_device)) / (_gamma_mo + 2 * eta_device) < 0.1

        plt.figure(figsize=(6.4, 3.2))
        plt.plot(_around, _T_weak, label="T(E), weak bonds")
        plt.plot(_around, (_gamma_mo / 2)**2 / ((_around - _level)**2 + ((_gamma_mo + 2 * eta_device) / 2)**2), "--",
                 label="Breit-Wigner")
        plt.xlabel("E (eV)"); plt.ylabel("T(E)"); plt.legend(); plt.tight_layout(); plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Read the plots.** A wider scan can reveal a resonance the narrower scan misses. The weak-contact example isolates a peak so you can compare its position, height, and width with the Breit–Wigner estimate.

    The chain and resonance benchmarks check the transmission calculation in known limits. They cannot establish the accuracy of the molecular energy levels.

    ### Experiment E · How much current flows?

    Use the equilibrium transmission and the transmission at 0.4 V to make two current estimates. Then check the small-voltage conductance and see how much of the current integral comes from the bias window and its thermal tails.
    """)


@app.cell
def _():
    G0 = 7.748091729e-5                                  # 2e^2/h, in siemens
    return (G0,)


@app.cell
def _(G0, f, np):
    def landauer_current(Es, Ts, V):
        """Integrate current in amperes on a uniform energy grid Es in eV.

        Ts contains one dimensionless transmission per grid point. V is in volts.
        """
        occupation_difference = f(Es, V / 2) - f(Es, -V / 2)
        energy_step = Es[1] - Es[0]
        return G0 * np.sum(Ts * occupation_difference) * energy_step

    return (landauer_current,)


@app.cell
def _(E_narrow, H0, H4, T_narrow, landauer_current, np, transmission):
    print(f"G = {transmission(np.array([0.0]), H0, 0.0)[0]:.4f} G0")
    _frozen_current = landauer_current(E_narrow, T_narrow, 0.4)
    _biased_current = landauer_current(E_narrow, transmission(E_narrow, H4, 0.4), 0.4)
    print(f"I(0.4 V): frozen {_frozen_current:.4e} A, "
          f"self-consistent {_biased_current:.4e} A")


@app.cell
def _(
    E_narrow,
    G0,
    H0,
    H4,
    T_narrow,
    f,
    kT,
    landauer_current,
    mid,
    np,
    transmission,
):
    # G0 = 2e^2/h from the SI's exact constants (2019)
    _e_SI, _h_SI = 1.602176634e-19, 6.62607015e-34
    print(f"G0 = 2e^2/h = {2 * _e_SI**2 / _h_SI:.12e} S = 1/({_h_SI / (2 * _e_SI**2):.3f} ohm); the cell above uses {G0}")
    assert abs(2 * _e_SI**2 / _h_SI - G0) / G0 < 1e-9

    # Linear response: G = G0 * integral of T(E) (-df/dE) dE, and I(V)/V -> G as V -> 0
    _grid = mid(-1.5, 1.5, 0.0005)
    _T_grid = transmission(_grid, H0, 0.0)
    _minus_df = f(_grid, 0.0) * (1 - f(_grid, 0.0)) / kT              # -df/dE, at E_F = 0
    _G_lin = G0 * np.sum(_T_grid * _minus_df) * (_grid[1] - _grid[0])
    _G_small = landauer_current(_grid, _T_grid, 1e-3) / 1e-3
    print(f"G0 * integral T (-f') dE = {_G_lin / G0:.6f} G0;   I(1 mV)/1 mV = {_G_small / G0:.6f} G0;   "
          f"T(E_F) = {transmission(np.array([0.0]), H0, 0.0)[0]:.6f} (the kT -> 0 limit)")
    assert abs(_G_small - _G_lin) / _G_lin < 1e-5

    assert landauer_current(_grid, _T_grid, 0.0) == 0.0
    print("Zero-bias current: 0 A (equal reservoir occupations).")

    # The bias window: the current from the window and 20 kT either side alone is the whole grid's -- the Fermi
    # functions' tails, e^-20 there, whatever the couplings
    _V_window = 0.4
    _window = (E_narrow > -_V_window / 2 - 20 * kT) & (E_narrow < _V_window / 2 + 20 * kT)
    _I_all = landauer_current(E_narrow, T_narrow, _V_window)
    _I_win = G0 * np.sum(T_narrow[_window] * (f(E_narrow[_window], _V_window / 2) - f(E_narrow[_window], -_V_window / 2))) * (E_narrow[1] - E_narrow[0])
    print(f"I(0.4 V) from {_window.sum()} of {len(E_narrow)} energies, the window and 20 kT: {_I_win:.6e} A; from all: {_I_all:.6e} A")
    assert abs(_I_win - _I_all) / _I_all < 1e-5

    # THE LOW-BIAS APPROXIMATION at 0.4 V: T(E, 0.4 V) against T(E, 0) inside the window
    _T_04 = transmission(E_narrow, H4, 0.4)
    print(f"inside the 0.4 V window |T(E, 0.4 V) - T(E, 0)| reaches {np.abs(_T_04 - T_narrow)[_window].max():.4f}; "
          f"the two currents differ by {abs(landauer_current(E_narrow, _T_04, _V_window) - _I_all) / _I_all:.2%}")

    _current_fine_grid = mid(-2, 2, 0.005)
    _current_fine = landauer_current(
        _current_fine_grid, transmission(_current_fine_grid, H4, 0.4), 0.4
    )
    _current_coarse = landauer_current(E_narrow, _T_04, 0.4)
    print(f"Fixed-H current, half spacing: change {_current_fine - _current_coarse:+.2e} A")
    assert _current_fine > 0


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Read the final comparison.** The first cell's conductance is $G_0T(E_F)$, the zero-temperature result. The second cell includes thermal averaging. At 0.4 V, the difference between the two current estimates measures the effect of using the equilibrium transmission for this junction.

    The small-bias result checks the thermal conductance integral. The 0.4 V comparison measures the approximation error for these parameters.

    ### What each experiment can establish

    | Experiment | Expected result | If the check disagrees |
    |---|---|---|
    | A · Leads | Decimation agrees with the analytical surface response | Check the retarded branch, hopping, and lead broadening |
    | B · Charge | Small SCF residual and spectral identity residual | Check mixing, energy resolution, and which broadenings enter each term |
    | C · Bias | Contacts shift by ±0.2 eV, while molecular levels also respond to charge | Check the bias sign and starting charge |
    | D · Transmission | $0\le T\le 1$ for one channel. A matched chain is nearly transparent and a weak contact produces a narrow peak | Check contact indexing, absorption and resonance resolution |
    | E · Current | Zero at equal occupations. Small-bias slope agrees with the thermal average | Check Fermi occupations, energy range, spacing and current units |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Further reading and parameter changes

    For a companion derivation, read the summary of the NEGF equations and the derivation from the one-electron Schrödinger equation in §§ 2–3 of Camsari, Chowdhury, and Datta’s [The Non-Equilibrium Green Function Method](https://arxiv.org/abs/2008.01275).

    **Sources by topic**

    - Lead decimation: [López Sancho, López Sancho and Rubio (1985)](https://doi.org/10.1088/0305-4608/15/4/009), J. Phys. F 15, 851–858.
    - Open-device Green’s functions and transport: [Datta (1995)](https://doi.org/10.1017/CBO9780511805776) and [Caroli et al. (1971)](https://doi.org/10.1088/0022-3719/4/8/018).
    - Bound-state occupation: [Dhar and Sen (2006)](https://doi.org/10.1103/PhysRevB.73.085119).
    - Coherent conductance and the interacting extension: [Landauer (1957)](https://doi.org/10.1147/rd.13.0223), [Büttiker (1986)](https://doi.org/10.1103/PhysRevLett.57.1761), and [Meir and Wingreen (1992)](https://doi.org/10.1103/PhysRevLett.68.2512).
    - SIESTA and TBtrans: [Brandbyge et al. (2002)](https://doi.org/10.1103/PhysRevB.65.165401), [Papior et al. (2017)](https://doi.org/10.1016/j.cpc.2016.09.022), and the Molbuilder transport guide in <code>docs/engines/transport.md</code>.

    ### When the benchmarks apply

    Start with the defaults. Change one parameter at a time and rerun Part II from the top. The examples below illustrate when an approximation can fail.

    | Assumption | Holds here | Example where it fails |
    |---|---|---|
    | Matched lead and device broadening for the chain and resonance benchmarks | Both are 1 meV by default | Set the two values differently. Experiment D still checks the one-channel transmission bound and skips the matched benchmarks. |
    | The bonding resonance is isolated | The default antibonding level is several widths away | Reducing the magnitude of the molecular hopping to 0.3 eV can make the second level affect the fit. |
    | The lead response changes slowly across the resonance | The bonding level sits well inside the band | A level only 0.5 eV from an edge can sample a rapidly changing self-energy. |
    | Numerical loss is small enough for the peak-location check | The default 1 meV broadening keeps the calculated peak within the benchmark tolerance | At 0.15 eV the peak shift can exceed the 3% width tolerance. |
    | Lead decimation is numerically stable | The iterative surface Green’s function agrees with the closed form to one part per million on the test grid | At very small lead broadening, roundoff can spoil this agreement even when the physical limiting curve is well defined. Compare with the closed form before relying on the result. |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part III · Follow the same quantities in a SIESTA calculation

    Part II built the inputs and outputs as Python arrays. A real calculation passes them between stages as files.

    | Stage | File | Role in the worked example |
    |---|---|---|
    | Periodic seed | <code>.DM</code> | Starting charge for the open device |
    | Electrodes | <code>.TSHS</code> | Lead Hamiltonian, overlap, and Fermi level |
    | Device at each bias | <code>.TS.HSX</code>, <code>.TSDE</code> | Converged Hamiltonian and density matrix |
    | Transmission | <code>.TBT.nc</code> | Transmission as a function of energy |
    | Results | <code>.transport.nc</code> | Every result as data: each point's transmission, conductance and current, the I–V and the bias treatment |

    TranSIESTA and TBtrans allow separate imaginary broadenings for the electrodes and the device. See the transport guide (§ 2a.13) for the corresponding settings.

    **Environment.** Run these cells on the <code>molbuilder-jupyternb</code> env, where JupyterLab's kernel and marimo both run, with Molbuilder importable. The tested reader used Python 3.12 and sisl 0.20.0. The notebook recipe includes sisl and netCDF4. See <code>docs/web/jupyter.md</code>, § 7, for setup. Use results produced by TranSIESTA and TBtrans in the separate <code>molbuilder-siesta</code> environment.

    Set <code>B</code> to your calculation folder, named by its place in the projects tree — <code>postprocess.structure_dir("&lt;project&gt;", "transport", "&lt;calculation&gt;")</code>, the same wherever the notebook runs. Leave <code>B = None</code> to skip the file reads. The default <code>ROWS</code> and <code>COLUMNS</code> show the bridge and its neighbors in the 22-atom hydrogen example in § 2.10 of <code>docs/engines/transport-physics.md</code>. Adjust these zero-based orbital slices for your device.

    The toy model assumes coherent, elastic, spin-degenerate transport in a mean field. General many-body correlations and inelastic scattering lie outside its scope. The toy and SIESTA calculations share the lead self-energies, the device Green’s-function construction and the transmission integral. The model’s prescribed voltage ramp and charge update are analogies for the self-consistent Kohn–Sham calculation at fixed lead boundary conditions. SIESTA’s orbital basis has overlap $S$, so the device inverse uses $zS-H-\Sigma_L-\Sigma_R$ and the orbital populations use both the density and overlap matrices.

    1. **Find the runs and read the lead.** The public Molbuilder API lists paths beneath the resolved calculation folder. A path is either a run such as <code>02_electrode_L/run-0</code> or a recorded point such as <code>04_device/run-1/v0.2</code>. Read the lead on-site block, coupling block and overlap to see what replaces the single toy-lead parameters.
    2. **Read provenance.** A point may start from a previous calculation or an earlier run. Check the run-level and point-level notes before interpreting bias differences.
    3. **Read the device.** Inspect the selected orbital rows and the Mulliken populations. The comparison uses only voltages in the same run and frame with matching recorded geometry and basis.
    4. **Read the results.** <code>molbuilder jobset summarize task</code> composes every result into the data file <code>&lt;label&gt;.transport.nc</code>: each point's transmission, TBtrans's own, per spin; its conductance and current; the I–V; and the bias treatment. <code>postprocess.read_transport_data</code> reads it (<code>docs/engines/transport-postprocessing.md</code>, § 3). The engine's matrices above have no such file: sisl reads them.

    For the hydrogen-chain example in the transport guide, one run printed 9 left-electrode orbitals and $E_F=-6.0169$ eV in the SIESTA reference. The device Mulliken total was 21.987 electrons. The TBtrans output had 401 energies between −2 and 2 eV relative to its Fermi reference, and transmission close to 1. These values describe that junction. Use the labels and dimensions to orient yourself when you substitute a different system.
    """)


@app.cell
def _():
    import json
    import re
    from pathlib import Path

    from molbuilder import postprocess
    # B -- YOUR TRANSPORT CALCULATION'S FOLDER, named by its place in the tree:
    # B = postprocess.structure_dir("<project>", "transport", "<calculation>")
    B = None
    # the rows of its hamiltonian to print, against the columns around them --
    # one per orbital, counted from 0: the hydrogen chain's bridge (one orbital an
    # atom, so engine indices 9-12 against 7-14); name yours'
    ROWS, COLUMNS = slice(9, 13), slice(7, 15)

    def block(M, isc, overlap=False):
        """One real-space block of a matrix: the cell's own (isc 0,0,0) or its
        coupling to the next cell along z (0,0,1)."""
        no, i = M.no, M.geometry.lattice.sc_index(isc)
        csr = M.tocsr(M.S_idx) if overlap else M.tocsr(0)
        return csr[:, i*no:(i+1)*no].toarray()

    def stage_folders(stage_directory):
        """Select the recorded run and point Paths for one stage directory.

        list_runs returns absolute paths when called with the resolved B.
        The first path component relative to B names the stage directory.
        """
        return [
            path for path in recorded_folders
            if path.is_relative_to(B / stage_directory)
        ]

    def folders_with(stage_directory, filename):
        """Return recorded folders that directly contain this point's output.

        A restart has its own run-N folder and recorded points. A gathered
        dependency under shared/ is input, not an output of this point.
        """
        return [path for path in stage_folders(stage_directory)
                if (path / filename).is_file()]

    def frame_of(point):
        """The frame a point is of: the folder above it where the point is a
        voltage's (v0, v0.2, f000/v0.2, ...), else the point itself."""
        return point.parent if re.fullmatch(r"v-?[0-9.]+", point.name) else point

    if B is None:
        print("Part III status: skipped (B = None).")
    else:
        import sisl

        B = B.expanduser().resolve()
        label = json.loads((B / "task.json").read_text())["run"]["name"]
        recorded_folders = postprocess.list_runs(B)
        _lead_runs = folders_with("02_electrode_L", f"{label}_L-electrode.TSHS")
        if not _lead_runs:
            raise FileNotFoundError("no completed left-electrode run is recorded")
        for _lead_run in _lead_runs:
            _lead = sisl.get_sile(_lead_run / f"{label}_L-electrode.TSHS")
            _HL = _lead.read_hamiltonian()
            print("left electrode", _lead_run.relative_to(B), ":", _HL.geometry.na, "atoms,",
                  _HL.no, "orbitals; E_F =", round(_lead.read_fermi_level(), 4), "eV")
            print("H00 (eV) =\n", block(_HL, [0, 0, 0]))
            print("H01 (eV) =\n", block(_HL, [0, 0, 1]))
            print("S00 =\n", block(_HL, [0, 0, 0], overlap=True))
        print("the device's points:", [str(p.relative_to(B)) for p in folders_with("04_device", f"{label}.TS.HSX")])
    return (
        B,
        COLUMNS,
        Path,
        ROWS,
        block,
        folders_with,
        frame_of,
        label,
        postprocess,
        sisl,
        stage_folders,
    )


@app.cell
def _(B, stage_folders):
    if B is None:
        print("Skipped provenance because no calculation folder is selected.")
    else:
        # Two components beneath B identify the attempt root: stage/run-N.
        _folders = set(stage_folders("04_device") + stage_folders("05_transmission"))
        _folders.update(B.joinpath(*p.relative_to(B).parts[:2]) for p in list(_folders))
        _notes = [path / name for path in sorted(_folders)
                  for name in (".gathered-from", ".continued-from")
                  if (path / name).is_file()]
        for _note in _notes:
            print(_note.relative_to(B), "→", _note.read_text().strip())
        if not _notes:
            print("No provenance notes in the recorded device and transmission folders.")


@app.cell
def _(B, COLUMNS, Path, ROWS, block, folders_with, frame_of, label, np, sisl):
    if B is None:
        print("Skipped device files because no calculation folder is selected.")
    else:
        _devices, _frames = {}, {}
        for _point in folders_with("04_device", f"{label}.TS.HSX"):
            _name = _point.relative_to(B / "04_device").as_posix()
            _hamiltonian = sisl.get_sile(_point / f"{label}.TS.HSX").read_hamiltonian()
            if not _hamiltonian.spin.is_unpolarized:
                print(f"{_name}: this example's matrix reader expects one spin channel.")
                continue
            _geometry = _hamiltonian.geometry
            _matrix = block(_hamiltonian, [0, 0, 0])
            _devices[_name] = (_matrix, _geometry)
            _frames.setdefault(frame_of(_point), []).append(_name)
            print(f"{_name}: H (eV), selected orbital block:", _matrix[ROWS, COLUMNS])

            _dm_file = _point / f"{label}.TSDE"
            if not _dm_file.is_file():
                print(f"{_name}: no density matrix available.")
                continue
            _density = sisl.get_sile(_dm_file).read_density_matrix(geometry=_geometry)
            _dm = _density.tocsr(0)
            _overlap = _hamiltonian.tocsr(_hamiltonian.S_idx)
            # For a real symmetric overlap, S_ji = S_ij, with the cell
            # translation reversed in the transpose. The sparse layout stores
            # the matching translated orbitals in the same column positions.
            if (not _density.spin.is_unpolarized or np.iscomplexobj(_dm.data)
                    or np.iscomplexobj(_overlap.data) or _dm.shape != _overlap.shape):
                print(f"{_name}: this example requires matching real, spin-summed matrices.")
                continue
            _q = np.asarray(_dm.multiply(_overlap).sum(axis=1)).ravel()
            print(f"{_name}: Mulliken population, {_q.sum():.3f} electrons in all:", _q.round(4))

        for _points in _frames.values():
            if len(_points) < 2:
                continue
            # Sort by voltage, so v10 follows v2 and negative biases come first.
            _first, *_, _last = sorted(_points, key=lambda name: float(Path(name).name[1:]))
            _h_first, _g_first = _devices[_first]
            _h_last, _g_last = _devices[_last]
            if (_h_first.shape != _h_last.shape or _g_first.na != _g_last.na
                    or not _g_first.equal(_g_last, R=True, atol=1e-5)):
                print(f"Skipped {_first} → {_last}: recorded geometry or basis differs.")
                continue
            print(f"Diagonal bias shift, H({_last}) − H({_first}) (eV):")
            print(np.diag(_h_last - _h_first).round(3))
        if not _devices:
            print("No supported device Hamiltonian files in the recorded points.")


@app.cell
def _(B, label, np, plt, postprocess):
    if B is None:
        print("Skipped transmission because no calculation folder is selected.")
    else:
        # Every result as data: the file `summarize task` composes from the runs.
        _data_file = B / f"{label}.transport.nc"
        if not _data_file.is_file():
            print(f"No {_data_file.name} yet: `molbuilder jobset summarize task` "
                  "writes it once the transmission has run.")
        else:
            _results = postprocess.read_transport_data(_data_file)
            _summary = {name: variable["data"] for name, variable
                        in _results["groups"]["summary"]["variables"].items()}
            print("bias treatment:", _results["attrs"]["treatment"])
            _energies, _frames = _summary["energy_ev"], _summary["frame"]
            _curves = []
            for _i, _frame in enumerate(_frames):
                for _j, _volts in enumerate(_summary["bias_v"]):
                    _name = (f"frame {_frame}, {_volts:g} V" if len(_frames) > 1
                             else f"{_volts:g} V")
                    if _summary["done"][_i, _j] != 1:
                        print(f"{_name}: no transmission yet")
                        continue
                    _values = _summary["transmission"][_i, _j]
                    print(f"{_name}: {_energies.size} energies, {_energies.min():.3f} "
                          f"to {_energies.max():.3f} eV, T = {np.nanmin(_values):.5f}"
                          f"–{np.nanmax(_values):.5f}; G = "
                          f"{_summary['conductance_g0'][_i, _j]:.4f} G0, "
                          f"I = {_summary['current_a'][_i, _j]:.4e} A")
                    _curves.append((_name, _values))
            if _curves:
                plt.figure(figsize=(6.4, 3.2))
                for _name, _values in _curves:
                    plt.plot(_energies, _values, label=_name)
                plt.xlabel("E − E_F (eV)")
                plt.ylabel("Transmission per spin")
                plt.legend()
                plt.tight_layout()
                plt.show()
            print(f"I–V, computed by {_results['attrs']['iv_computed']}:")
            for _i, _frame in enumerate(_frames):
                _where = f"frame {_frame}, " if len(_frames) > 1 else ""
                for _volts, _current in zip(_summary["iv_bias_v"],
                                            _summary["iv_current_a"][_i]):
                    print(f"  {_where}{_volts:g} V: {_current:.4e} A")


if __name__ == "__main__":
    app.run()
