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
    # How does a vibration change a molecular property?

    Start with methanol at its relaxed geometry. For every displacement along a thermal mode, the opposite displacement is equally likely. The signed, first-order change in the C–O bond length therefore averages to zero. The actual length depends on the three-dimensional geometry and can have a different average from its value at rest. **How large is that motion?** We will measure the squared change in the carbon-to-oxygen vector, calculate it on three geometries, and compare the weighted average with the prediction from a single vibrational mode.

    **Before you begin.** You will use vectors to describe atomic positions, a second derivative to describe the curvature of an energy surface, and a weighted mean to combine measurements. For a visual introduction to motion near the bottom of an energy well, see the [DePrince Lab harmonic oscillator tutorial](https://www.chem.fsu.edu/~deprince/tutorials/jupyter_notebooks/vibration/vibration.html).

    **First reading.** Follow the diagram and run the methanol example immediately below it. You can stop at its interpretation. The rest of the notebook gives the derivations, sampling experiments, engine comparisons and software checks in executable order.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Terms you will meet

    | Term | Meaning here |
    |---|---|
    | Hessian | A matrix of second derivatives of the energy. Its entry $H_{ij}$ tells how the energy gradient along coordinate $i$ changes as coordinate $j$ moves. Force is the negative gradient, so $\partial F_i/\partial R_j=-H_{ij}$. |
    | Mass weighting | Accounting for atomic masses when finding the patterns and frequencies of vibration. |
    | Normal mode and normal coordinate | A mode gives the pattern of atomic motion. Its coordinate $Q$ gives the signed distance along that pattern in Å√amu. Multiplying by an atom’s mode vector gives its displacement in Å. |
    | Zero-point motion | The spread in position that a quantum oscillator retains in its lowest energy state. |
    | Quadrature | Approximating an integral by evaluating a quantity at selected positions and combining the values with assigned weights. |
    | Antithetic sampling | Pairing a random draw with its mirror. Later examples estimate sampling error from the independent pair means. |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## From a vibration result to a property average

    Read each row from left to right. The first four steps describe the molecule and its motion. The last four use the chosen motion to estimate a property. The implementation guide below gives the Python call for each step.
    """)


@app.cell(hide_code=True)
def _():
    # Cell tags: plot
    # Read each row from left to right, then follow the arrow to the next row.
    import matplotlib.pyplot as plt

    _stages = [
        ("1   Reference geometry", "Positions, masses and free atoms", "2   Energy curvature", "Find the Hessian at a stationary geometry"),
        ("3   Normal modes", "Frequencies and atomic displacements", "4   Vibrational states", "Choose a position distribution for each mode"),
        ("5   Coordinates and weights", "Draw samples or choose quadrature nodes", "6   Molecular geometries", "Add the displacement from each selected mode"),
        ("7   Property per geometry", "Evaluate each frame with the same settings", "8   Property average", "Sum the weighted values and assess convergence"),
    ]
    _fig, _ax = plt.subplots(figsize=(8.4, 5.4))
    _ax.set(xlim=(0, 2), ylim=(0, 4))
    _ax.axis("off")
    # Blue rows describe the physical model. Green rows use it to compute an average.
    for _row, (_left, _left_detail, _right, _right_detail) in enumerate(_stages):
        _y = 3.5 - _row
        for _col, (_title, _detail) in enumerate(((_left, _left_detail), (_right, _right_detail))):
            _color = "#e9f1f9" if _row < 2 else "#e5f3ec"
            _ax.add_patch(plt.Rectangle((_col + .02, _y - .33), .93, .66, color=_color))
            _ax.text(_col + .06, _y + .08, _title, fontsize=12, weight="bold")
            _ax.text(_col + .06, _y - .17, _detail, fontsize=9)
        _ax.annotate("", xy=(1.02, _y), xytext=(.95, _y), arrowprops=dict(arrowstyle="->"))
        if _row < 3:
            # Route the return arrow through the gap between rows.
            _ax.plot([1.49, 1.49, .49], [_y-.33, _y-.49, _y-.49], color=".45", lw=1)
            _ax.annotate("", xy=(.49, _y-.67), xytext=(.49, _y-.49),
                         arrowprops=dict(arrowstyle="->", color=".45"))
    _fig.tight_layout()
    plt.show()
    return (plt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try it with methanol

    1. **Read the structure and mode.** Methanol has six atoms. For this free, nonlinear molecule, removing three translations and three rotations leaves twelve vibrations. In this run, mode 3 changes the C–O bond length most strongly per unit normal coordinate. To identify it, project the relative motion of O and C onto the bond direction and compare the absolute projection across all twelve modes. A4 carries out that comparison.
    2. **Choose where to place the atoms.** At 300 K this harmonic mode has a Gaussian distribution of positions. Three quadrature nodes represent its center and two opposite displacements. All other coordinates stay at their reference values.
    3. **Measure the movement.** Write the C–O vector as $\mathbf b=\mathbf R_{\rm O}-\mathbf R_{\rm C}$. For each frame measure $P_i=\lVert\mathbf b_i-\mathbf b_0\rVert^2$ in Å². Both stretching and changes in direction contribute to this measure.
    4. **Combine the measurements.** Multiply each value by its weight and sum. Since the bond vector changes linearly with $Q$, the squared change is quadratic. Its exact harmonic mean is the coordinate variance $\sigma_Q^2$ times the squared difference between the two atoms’ mode vectors.

    **Read the output.** Predict which frames give the same squared change before looking at the three rows. The last two numbers compare the estimate from actual frame coordinates with the prediction from the mode shape.
    """)


@app.cell
def _():
    from molbuilder import data_dir
    from molbuilder.postprocess import states, vibration
    import numpy as np

    # Read the completed run and select the C–O stretch identified in section A4.
    _example_run = data_dir() / "examples/vibration-frames-run/methanol/01_freq/run-0"
    _example_vib = vibration(_example_run)
    _example_mode = _example_vib.mode(3)
    _carbon, _oxygen = (_example_vib.element_symbols.index(symbol) for symbol in ("C", "O"))
    print(f"{len(_example_vib.modes)} modes; selected frequency {_example_mode.frequency_cm1:.1f} cm⁻¹")

    # Place three geometries along this mode using its thermal position distribution.
    _thermal_mode = _example_mode.bind(states.thermal(temperature_k=300))
    _example_frames = _thermal_mode.frames(3)
    _positions = _example_frames.positions_ang
    _reference = np.asarray(_example_vib.positions_ang)

    # Measure each frame relative to the same reference bond vector.
    _bond_change = (_positions[:, _oxygen] - _positions[:, _carbon]) - (_reference[_oxygen] - _reference[_carbon])
    _squared_change = np.sum(_bond_change**2, axis=1)
    print(" Q (Å√amu)     weight     squared change (Å²)")
    for _q, _weight, _value in zip(_example_frames.q_amu12_ang[:, 0], _example_frames.weights, _squared_change):
        print(f"{_q:10.5f}   {_weight:8.5f}     {_value:.8f}")

    # Compare the weighted sum with the harmonic oscillator's second moment.
    _shape = _example_mode.eigenvector_canonical_over_atoms_per_amu12
    _prediction = _thermal_mode.spread_amu12_ang**2 * np.sum((_shape[_oxygen] - _shape[_carbon])**2)
    np.testing.assert_allclose(_example_frames.weights @ _squared_change, _prediction, rtol=1e-12, atol=0)
    print(f"Weighted mean {_example_frames.weights @ _squared_change:.8f} Å²")
    print(f"Mode prediction {_prediction:.8f} Å²")
    return np, states, vibration


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="student-interpretation"></a>
    **Why three frames give the exact answer here.** The change in the bond vector is proportional to $Q$, so its squared length is proportional to $Q^2$. Three-point Gaussian quadrature reproduces the thermal Gaussian average of every polynomial through degree five. That includes this quadratic measure. The center contributes zero, and the two opposite displacements contribute equally. For a general response, increase the quadrature order and compare estimates. B10 works through that check for an exponential response. [Gaussian quadrature exactness, NIST DLMF §3.5(v)](https://dlmf.nist.gov/3.5.v).

    **End of the student tutorial.** You have calculated a property on displaced structures and checked its weighted mean against the mode prediction. The method section below explains when the same averaging step can be applied to current through a junction.

    ## Where to go after the methanol tutorial

    The three-frame example supplied both the mode and the averaging rule. The full calculation asks two questions. Which vibrations should we include? Once several modes move together, how accurately can a finite set of geometries predict a property average?

    1. [Theory and setup](#review-background). Generalize the one-coordinate average and set up the two example runs.
    2. [Part A](#cell-02) · A1–A5. Identify the methanol C–O stretch and check how far straight displacements distort the bonds.
    3. [Part B](#cell-37) · B1–B7, then B10. Compare sampled means with an exact prediction, interpret their error bars, then return to weighted nodes for one mode.

    Use these links to read. To reproduce the figures, run the notebook from the top. Part B uses the setup and mode selections from Part A.

    After B10, choose [the supplements](#review-supplement-heading) for spectroscopy and isotope examples, [the software appendix](#b203b3f2) for export and restart (A13, B8–B9), or [the scientific readings](#scientific-readings-end) for background reading.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="review-background"></a>
    ## From the bond example to a general property

    The bond example averaged over one coordinate. For several modes, each set of coordinates $\mathbf Q$ specifies a geometry $\mathbf R(\mathbf Q)$. The model assigns that set a probability density $p(\mathbf Q)$. The goal is to average the property over this density:

    $$
    \langle P\rangle=\int P\!\left(\mathbf R(\mathbf Q)\right)p(\mathbf Q)\,d\mathbf Q.
    $$

    Even when positive and negative displacements occur equally often, a nonlinear property can have a different average from its value at the reference geometry. The next derivation supplies the geometry and density that enter this integral.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The theoretical framework in four steps

    ### 1. A local energy surface gives the modes

    Let $\mathbf u$ be the Cartesian displacement from the reference structure. Near that structure, expand the potential energy as

    $$
    E(\mathbf R^0+\mathbf u) = E_0 + \mathbf g^T\mathbf u + \tfrac12\mathbf u^T H\mathbf u + O(\lVert\mathbf u\rVert^3).
    $$

    Here $\mathbf g$ is the energy gradient (the negative of the force) and $H$ is the Hessian, the matrix of second derivatives of energy with respect to atomic coordinates. At a stationary reference structure, the gradient is approximately zero on the atoms allowed to move. If atoms are held fixed, the calculation works on the free-atom coordinates while the held atoms remain part of the electronic structure and its forces.

    Mass weighting turns the free-coordinate Hessian into a normal-mode problem:

    $$
    D = M_F^{-1/2} H_{FF} M_F^{-1/2}, \qquad \Pi D\Pi\,\mathbf e_k=\omega_k^2\mathbf e_k, \qquad \mathbf L_k=M_F^{-1/2}\mathbf e_k.
    $$

    Here $M_F$ contains the free-coordinate masses and $\Pi$ projects onto the space perpendicular to the allowed rigid motions in mass-weighted coordinates. For eigenvectors in that space, the eigenvalue gives the squared angular frequency. Its positive square root gives angular frequency $\omega_k$; the eigenvector gives the mode shape. In the normalization used here, $\sum_{A\in F} m_A\,\mathbf L_{Ak}\cdot\mathbf L_{A\ell}=\delta_{k\ell}$. Thus a normal coordinate $Q_k$ has units of Å√amu, and atom $A$ moves by $Q_k\mathbf L_{Ak}$. The reference geometry and the mode shape are separate: $Q_k$ sets the signed amount of motion, while $\mathbf L_k$ sets how atoms share it.

    ### 2. A quantum state sets the coordinate distribution

    Within the harmonic approximation, each normal mode is an independent quantum oscillator:

    $$
    \hat H_{\mathrm{vib}} = \sum_k \left(\frac{\hat P_k^2}{2}+\frac{\omega_k^2\hat Q_k^2}{2}\right).
    $$

    For a thermal state, the position probability is Gaussian. Its width includes zero-point motion and thermal excitation:

    $$
    p_k(Q_k)=\frac{1}{\sqrt{2\pi\sigma_k^2}}\exp\!\left(-\frac{Q_k^2}{2\sigma_k^2}\right).
    $$

    $$
    \bar n_k=\frac{1}{e^{\hbar\omega_k/(k_BT)}-1}, \qquad
    Q_{\mathrm{zp},k}=\sqrt{\frac{\hbar}{2\omega_k}}, \qquad
    \sigma_k^2=\langle Q_k^2\rangle=Q_{\mathrm{zp},k}^2(2\bar n_k+1).
    $$

    Other supported states can have a different probability shape. In particular, a one-quantum state and a thermal distribution with the same variance need not have the same higher moments. This notebook compares those cases instead of treating equal variance as equal distributions.

    ### 3. Coordinates become geometries, not trajectories

    For the selected mode set $\mathcal M$, add the displacements to form one static frame:

    $$
    \mathbf R_A(\mathbf Q)=\mathbf R_A^0+\sum_{k\in\mathcal M}Q_k\mathbf L_{Ak}.
    $$

    Under the independent-mode model used by the snapshot sampler, $p(\mathbf Q)=\prod_{k\in\mathcal M}p_k(Q_k)$. Random sampling draws from this distribution; deterministic quadrature places nodes and weights to reproduce selected moments. Neither method assigns time to a frame.

    ### 4. The property is averaged over those geometries

    A downstream calculation returns $P_i=P(\mathbf R_i)$ for frame $i$. With normalized frame weights $w_i$, the estimate is $\widehat{\langle P\rangle}=\sum_iw_iP_i$. The sampler supplies geometries and weights; the downstream engine supplies property values. The harmonic approximation governs the nuclear distribution and linear displacement map, not the shape of the property response $P(\mathbf R)$.

    This distinction is central: the method can average a nonlinear property over a harmonic coordinate distribution. For equally weighted independent random frames, use the standard error of the sample mean; for antithetic pairs, use pair means; for deterministic quadrature, compare increasing orders or an analytic benchmark rather than reporting a Monte Carlo standard error.

    **When can we average a junction current this way?** Suppose an electron crosses the junction while the nuclei move so little that each geometry can be treated as fixed. At a given bias $V$, compute the steady elastic current for each geometry with the same electrode conditions and electronic settings. The weighted current is then

    $$
    \bar I(V)\approx\sum_i w_i(V)\,I(V;\mathbf R_i).
    $$

    The weights must represent the nuclear state sampled by the measurement. For a time-averaged current, the measurement must sample that distribution. Reusing thermal weights across voltages assumes that the bias leaves the distribution effectively unchanged. If the current heats a mode, its population must be determined for that bias. Electron scattering that creates or destroys vibrational quanta requires an explicit electron–vibration treatment. The methanol exercise tests the averaging step with a known property; it supplies no junction currents.

    For a deeper treatment of normal coordinates and molecular symmetry, see [Wilson, Decius and Cross, *Molecular Vibrations*](https://store.doverpublications.com/products/9780486639413).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Applying the model to these runs

    Methanol has six free atoms. The CO₂ run holds the carbon fixed, so stationarity is required only for the free oxygens. Use residual forces from the underlying relaxation when judging a new run. The methanol example lacks a stored relaxation-settings record.

    Part B samples the selected modes independently. A5 examines the soft torsion to show why the example excludes it. Its bond-length diagnostic measures geometric distortion. Establishing the accuracy of the potential energy or the target property at large displacements requires additional calculations.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How the theory maps onto molbuilder

    The code is layered so that engine results, vibrational states, frame creation, and the downstream property calculation remain separate.

    | Layer | Main interface in this notebook | What it represents | Main implementation |
    |---|---|---|---|
    | Read a completed run | `vibration(run_folder)` | Frequencies, mode vectors, masses, constraints, and recorded reference data | Public entry point in `molbuilder/postprocess.py`; vibration objects in `molbuilder/vibration.py` |
    | Define a mode state | `states.thermal(...)`, `states.level(...)`, `.add_quantum()` | A state prescription that yields a coordinate distribution when bound to a mode | State chains in `molbuilder/oscillator_state.py`, densities in `molbuilder/distribution.py` |
    | Make one-mode frames | `v.mode(k).bind(state).frames(nodes)` | Coordinate nodes and quadrature weights for one mode | `ModeDistribution` and `Frames` in `molbuilder/vibration.py` |
    | Make multi-mode snapshots | `v.motion(state, modes=...).sample(n, seed=..., antithetic=False)` | Independent draws for selected modes, assembled into molecular geometries | `Motion` and `Snapshots` in `molbuilder/vibration.py` |
    | Save and reopen frames | `write_frame_set(...)`, `read_frame_set(...)` | Geometry files plus weights and provenance needed to reproduce their meaning | `molbuilder/vibration_frames.py`, exposed through `molbuilder/postprocess.py` |
    | Evaluate the target property | A downstream calculation on each frame | The physical observable, such as a transport property | Outside this notebook; this example uses an analytic model response instead |

    With `antithetic=False`, 100 snapshots use 100 independent coordinate draws. With `antithetic=True`, the same budget gives 50 independent draws and their 50 mirrors. The symmetric states used here give both signs equal probability. B5 computes the uncertainty across pair means, and B6 shows when pairing helps.

    ### Setup for the full calculation

    Both engines use the normal-mode routines in `molbuilder/spectra/normal_modes.py`. The setup below reads their completed results, copies the examples to a temporary project and sets the sampling seed. Section A starts by counting the vibrations allowed by each geometry.

    ### Using another run

    Save the notebook under your own name before changing the inputs. In the setup cell, set `methanol_calc` and `co2_calc` to the calculation directories containing `task.json`, then select the appropriate run folders. The CO₂ optical examples require a SIESTA run with Raman data. The example-specific mode assignments, atom selections and numerical expectations need review when you change molecules.

    The scientific checks compare quantities with independent formulas, stored invariants or named measurements under the stated conditions. For the assumptions behind those comparisons, see [normal modes](/documents?doc=science/normal-modes.md), [vibrational averaging](/documents?doc=science/vibrational-averaging.md) and [optical response](/documents?doc=science/vibrational-optical-response.md). The [vibration calculation](/documents?doc=engines/vibration.md), [frame toolkit, §6.1](/documents?doc=engines/vibration-frames.md) and [postprocessing guide](/documents?doc=engines/vibration-postprocessing.md) describe the corresponding implementation.
    """)


@app.cell
def _(np, states):
    import hashlib
    import json
    import math
    import os
    import shutil
    import tempfile
    from pathlib import Path

    import xarray as xr
    from scipy import constants, special

    import molbuilder

    # THE TWO CALCULATIONS THIS NOTEBOOK READS, carried in molbuilder's package: a
    # PySCF methanol and a SIESTA CO2 whose carbon is held.  Yours: its calculation's
    # folder, the one holding its task.json.
    _carried = molbuilder.data_dir() / "examples" / "vibration-frames-run"
    methanol_calc, co2_calc = _carried / "methanol", _carried / "CO2"

    # A TEMPORARY PROJECTS TREE, a new one each time this cell runs: both calculations copied
    # in as project P's, every file below written there.
    scratch = tempfile.TemporaryDirectory(prefix="vibration-module-")
    tree = Path(scratch.name) / "projects"
    for _calc in (methanol_calc, co2_calc):
        shutil.copytree(_calc, tree / "P" / "spectrum" / _calc.name)
    os.environ["MOLBUILDER_PROJECTS"] = str(tree)

    from molbuilder.postprocess import (RAMAN_STEPS, Oscillator, activity_classes, atom_index_map, dist,
                                        export, infrared_view, openable, oscillator, outermost_move,
                                        projects_root, raman_step_q, raman_step_words, raman_view,
                                        raman_stages, read_frame_set, read_optical_data, read_raman_data,
                                        read_spectra_data, read_steps, read_structure, sampling,
                                        structure_dir, topic_dir, weights_for_set, write_frame_set)
    from molbuilder.postprocess import is_imaginary, largest_move, projected_on_mode

    # EACH CALCULATION'S VIBRATION RUN, in the copy: the run holding its result, here
    # a first launch's run-0.  Yours: run-<n> -- every launch makes a new run.
    run_folder = structure_dir("P", "spectrum", methanol_calc.name) / "01_freq" / "run-0"
    co2_folder = structure_dir("P", "spectrum", co2_calc.name) / "01_freq" / "run-0"
    assert projects_root() == tree
    T = 300.0                                # the temperature every state below starts at, K
    warm = states.thermal(temperature_k=T)   # a thermal start at T -- a chain of one step
    SEED = 20261127                          # base seed for reproducible draws


    def one_epsilon(got, want):
        # science § 2e.6's one epsilon: within 1e-12 of the size of what is compared
        want = np.asarray(want, dtype=float)
        return float(np.abs(np.asarray(got, dtype=float) - want).max()) <= 1e-12 * float(np.abs(want).max())


    def refused(call):
        # a call molbuilder must refuse by name: its words, a path in the temporary tree written from the
        # tree's top; a call that answers stops the notebook here
        try:
            call()
        except ValueError as said:
            words = str(said)
            for top in {str(tree.resolve()), str(tree)}:
                words = words.replace(top + os.sep, "")
            return words
        raise AssertionError("not refused")


    print("the runs' folders, in the temporary tree:", run_folder.relative_to(tree), "and",
          co2_folder.relative_to(tree))
    return (
        Oscillator,
        Path,
        RAMAN_STEPS,
        SEED,
        T,
        activity_classes,
        atom_index_map,
        co2_calc,
        co2_folder,
        constants,
        dist,
        export,
        hashlib,
        infrared_view,
        is_imaginary,
        json,
        largest_move,
        math,
        methanol_calc,
        one_epsilon,
        openable,
        oscillator,
        outermost_move,
        projected_on_mode,
        raman_stages,
        raman_step_q,
        raman_step_words,
        raman_view,
        read_frame_set,
        read_optical_data,
        read_raman_data,
        read_spectra_data,
        read_steps,
        read_structure,
        refused,
        run_folder,
        sampling,
        special,
        topic_dir,
        tree,
        warm,
        weights_for_set,
        write_frame_set,
        xr,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="cell-02"></a>
    # Part A — Which vibrations should we sample?

    The tutorial supplied a stretch coordinate. With a new molecule, you first have to find it. Count the allowed vibrations, inspect how the atoms move, then use the thermal widths and bond distortions to decide which motions belong in the sampling model.

    ## A1. Count the independent vibrations

    A translation shifts every atom together. A rotation turns the whole molecule. Neither changes the energy of an isolated molecule. Six free methanol atoms therefore give twelve internal vibrations. Holding the central carbon in linear CO₂ leaves four.

    In the next cell, build the rigid motions allowed by each geometry, subtract their count from the number of free coordinates, then inspect the signs of the frequencies.

    [Detailed equations, settings and checks](#aeb9d0f4)
    """)


@app.cell
def _(
    Path,
    co2_folder,
    is_imaginary,
    json,
    np,
    openable,
    run_folder,
    vibration,
):
    # A1. Count the independent vibrations
    v = vibration(run_folder)                      # the PySCF methanol
    w = vibration(co2_folder)                      # the SIESTA CO2, its carbon held
    def whole_body_motions(positions):
        # three slides, then three turns about the geometric centre: a column each, over every atom's x, y, z
        R = np.asarray(positions, dtype=float)
        columns = [np.tile(e, (len(R), 1)) for e in np.eye(3)]
        columns += [np.cross(e, R - R.mean(axis=0)) for e in np.eye(3)]
        return np.stack([col.reshape(-1) for col in columns], axis=1)


    def rigid_motions(positions, held, tol=1e-3):
        # science/normal-modes.md § 3.1's rank rule: of the whole-body motions, the combinations that
        # move no held atom, and of those the ones that move a free atom -- an orthonormal basis of
        # them over the free atoms' x, y, z, a motion under tol Å per unit counting as none
        G = whole_body_motions(positions).reshape(len(positions), 3, 6)
        free = [i for i in range(len(positions)) if i not in held]
        keep = np.eye(6)
        if held:
            _, s, vt = np.linalg.svd(G[held].reshape(-1, 6))
            keep = vt[int((s > tol).sum()):].T                     # null(G_held)
        u, s, _ = np.linalg.svd(G[free].reshape(-1, 6) @ keep, full_matrices=False)
        return u[:, :int((s > tol).sum())]


    print()
    for _x in (v, w):
        _held = sorted(set(range(len(_x.element_symbols))) - set(_x.free_atom_idxs))
        _n_free, _n_rigid = len(_x.free_atom_idxs), rigid_motions(_x.positions_ang, _held).shape[1]
        _removed = json.loads(Path(openable(_x.run)[0]).read_text())["thermo"]["n_rigid_removed"]
        assert len(_x.modes) == 3 * _n_free - _n_rigid and _n_rigid == _removed
        print(f"{' '.join(_x.element_symbols)}: {_n_free} free atoms, {_n_rigid} whole-body motions removed, "
              f"{3 * _n_free} - {_n_rigid} = {len(_x.modes)} modes")
    # The imaginary flag, one rule: a mode is imaginary where its wavenumber is negative -- none here
    assert (is_imaginary(-12.5), is_imaginary(0.0)) == (True, False)
    assert not any(m.has_imag or is_imaginary(m.frequency_cm1) for m in v.modes + w.modes)
    # This methanol's and this CO2'S: a bent molecule with nothing held, 3N - 6; a straight one held at its
    # centre, two free atoms and the two turns about the held one
    assert len(v.modes) == 3 * len(v.element_symbols) - 6 and len(w.modes) == 3 * 2 - 2
    return rigid_motions, v, w


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A2. Read a mode as an atomic displacement

    A mode gives a direction for each atom. Multiply those directions by the same signed coordinate to build a geometry. The masses enter the normalization, so the largest arrow and the largest share of the motion can belong to different atoms.

    For atom $A$, the displacement is $Q_k\mathbf L_{Ak}$. Its share of the mode is $m_A|\mathbf L_{Ak}|^2$. Summed over atoms, the shares equal one.

    In the following cells, calculate the ground-state width from each frequency, distribute the motion among atoms, then read the stacked bars by atom group.

    [Detailed equations, settings and checks](#5c3fd811)
    """)


@app.cell
def _(constants, math, np, one_epsilon, v):
    # A2. Read a mode as an atomic displacement
    hbar, c_cm, amu = constants.hbar, 100.0 * constants.c, constants.atomic_mass   # J s, cm/s, kg
    E_h = constants.physical_constants["Hartree energy"][0]                         # J


    def q_zp_codata(nu_cm1):
        # Q_zp = sqrt(hbar / 2 omega), omega = 2 pi c nu (science § 2b.1), in amu½·Å
        return math.sqrt(hbar / (2 * 2 * math.pi * c_cm * nu_cm1) / amu) * 1e10


    el, r0, mass = v.element_symbols, v.positions_ang, np.asarray(v.masses_amu)
    C, O = el.index("C"), el.index("O")                                    # this methanol's C-O bond
    hydroxyl = min((i for i, e in enumerate(el) if e == "H"), key=lambda i: np.linalg.norm(r0[i] - r0[O]))
    methyl = [i for i, e in enumerate(el) if e == "H" and i != hydroxyl]   # the three H on the carbon
    # This run's setting: nothing held, so a free atom's row is its atom's -- on a run of your own with atoms
    # held, take each per-atom array below at v.free_atom_idxs
    assert list(v.free_atom_idxs) == list(range(len(el)))
    print(f"{'mode':>4} {'cm⁻¹':>8} {'Q_zp':>7} {'largest':>8} {'mu amu':>7} {'k mdyn/Å':>9}   shares: C, O, methyl H, hydroxyl H")
    for _m in v.modes:
        _L = _m.eigenvector_canonical_over_atoms_per_amu12                 # a row per atom, amu⁻½
        _qzp = q_zp_codata(_m.frequency_cm1)
        _mu = 1.0 / float((_L ** 2).sum())
        _k_mdyn = (2 * math.pi * c_cm * _m.frequency_cm1) ** 2 * _mu * amu / 100.0   # N/m to mdyn/Å
        _share = mass * (_L ** 2).sum(axis=1)
        assert math.isclose(_m.zero_point_amplitude_amu12_ang, _qzp, rel_tol=1e-8)
        assert np.allclose(_m.zero_point_displacement_ang, _qzp * _L, rtol=1e-8, atol=1e-12)
        assert math.isclose(_m.largest_zero_point_move_ang, _qzp * np.linalg.norm(_L, axis=1).max(), rel_tol=1e-8)
        assert one_epsilon(_m.motion_share, _share) and math.isclose(_share.sum(), 1.0, rel_tol=1e-12)
        _by_element = _m.motion_shares(by="element")
        assert all(math.isclose(_by_element[e], _share[[i for i, x in enumerate(el) if x == e]].sum(), rel_tol=1e-12)
                   for e in _by_element)
        assert math.isclose(_m.reduced_mass_amu, _mu, rel_tol=1e-12)
        assert math.isclose(_m.force_constant_mdyn_per_ang, _k_mdyn, rel_tol=1e-8)
        # A coordinate to atom moves, and back: u = Q L, then Q = sum_A m_A L_A . u_A
        assert np.array_equal(_m.displacement(0.05), 0.05 * _L)
        assert math.isclose(_m.coordinate(_m.displacement(0.05)), 0.05, rel_tol=1e-12)
        assert one_epsilon(_m.displacement(zero_point_amplitudes=1.0), _m.zero_point_amplitude_amu12_ang * _L)
        # ... AND THE GEOMETRY THERE, R0 + q L
        assert one_epsilon(_m.displaced(0.05), r0 + 0.05 * _L)
        print(f"{_m.index_1based:>4} {_m.frequency_cm1:>8.1f} {_qzp:>7.4f} {_m.largest_zero_point_move_ang:>7.4f}Å "
              f"{_mu:>7.4f} {_k_mdyn:>9.4f}   {_share[C]:.3f} {_share[O]:.3f} {_share[methyl].sum():.3f} {_share[hydroxyl]:.3f}")

    # This run's: its species labels are its elements, so the shares by label are those by element
    assert v.mode(3).motion_shares(by="label") == v.mode(3).motion_shares(by="element")
    return C, E_h, O, amu, c_cm, el, hydroxyl, mass, methyl, q_zp_codata, r0


@app.cell
def _(math, np, one_epsilon, q_zp_codata, r0, v):
    # Reconstruct a geometry from two simultaneous mode displacements.
    # Several modes at once, R0 + sum_k q_k L_k -- the one rule every frame's geometry is made by
    _moved = v.displaced({3: 0.12, 9: -0.05})
    assert one_epsilon(_moved, r0 + 0.12 * v.mode(3).eigenvector_canonical_over_atoms_per_amu12
                       - 0.05 * v.mode(9).eigenvector_canonical_over_atoms_per_amu12)

    # Another frequency: one mode at nu', its pattern kept and its Q_zp CODATA's at nu' ...
    _m3 = v.mode(3)
    _slower = _m3.with_frequency(0.96 * _m3.frequency_cm1)
    assert np.array_equal(_slower.eigenvector_canonical_over_atoms_per_amu12, _m3.eigenvector_canonical_over_atoms_per_amu12)
    assert math.isclose(_slower.zero_point_amplitude_amu12_ang, q_zp_codata(0.96 * _m3.frequency_cm1), rel_tol=1e-8)
    # ... and every mode scaled: f nu, the run's own frequency kept beside it, two scales compounding
    scaled = v.with_frequency_scale(0.96)
    assert (v.frequency_scale, scaled.frequency_scale) == (1.0, 0.96)
    assert one_epsilon([m.frequency_cm1 for m in scaled.modes], [0.96 * m.frequency_cm1 for m in v.modes])
    assert [m.result_frequency_cm1 for m in scaled.modes] == [m.frequency_cm1 for m in v.modes]
    assert math.isclose(scaled.with_frequency_scale(0.98).frequency_scale, 0.96 * 0.98, rel_tol=1e-15)
    print(f"\nmode 3 at 0.96 of its frequency: {_slower.frequency_cm1:.2f} cm⁻¹, Q_zp {_m3.zero_point_amplitude_amu12_ang:.4f} -> "
          f"{_slower.zero_point_amplitude_amu12_ang:.4f} amu½·Å; every mode scaled by {scaled.frequency_scale}: mode 3 at "
          f"{scaled.mode(3).frequency_cm1:.2f} cm⁻¹, the run's own {scaled.mode(3).result_frequency_cm1:.2f} kept beside it")
    return (scaled,)


@app.cell
def _(E_h, Path, c_cm, constants, json, math, openable, run_folder, v):
    # Sum the zero-point energy contributions and compare with the stored total.
    # The zero-point energy, 1/2 sum_k h c nu_k, against the thermochemistry the run stored
    _thermo = json.loads(Path(openable(run_folder)[0]).read_text())["thermo"]
    _zpe = 0.5 * sum(m.frequency_cm1 for m in v.modes) * constants.h * c_cm / E_h
    assert math.isclose(_thermo["zpe_eh"], _zpe, rel_tol=1e-8)
    print(f"\nthe zero-point energy: {_zpe:.6f} Eh, {_zpe * E_h / constants.e:.4f} eV -- the record's thermochemistry "
          f"states {_thermo['zpe_eh']:.6f} Eh at {_thermo['temperature_K']:g} K ({_thermo['regime']})")


@app.cell
def _(C, O, hydroxyl, methyl, np, plt, v):
    # Cell tags: plot
    # A2. Read a mode as an atomic displacement
    _fig, _ax = plt.subplots(figsize=(9.6, 3.6))
    _parts = (("C", lambda s: s[C]), ("O", lambda s: s[O]), ("methyl H", lambda s: s[methyl].sum()),
              ("hydroxyl H", lambda s: s[hydroxyl]))
    _bottom = np.zeros(len(v.modes))
    for _name, _part in _parts:
        _height = np.array([_part(np.asarray(m.motion_share)) for m in v.modes])
        _ax.bar([m.index_1based for m in v.modes], _height, bottom=_bottom, label=_name)
        _bottom += _height
    _ax.set_xticks([m.index_1based for m in v.modes],
                   [f"{m.index_1based}\n{m.frequency_cm1:.0f}" for m in v.modes], fontsize=8)
    _ax.set_xlabel(r"mode (its number, then its frequency in cm$^{-1}$)")
    _ax.set_ylabel(r"share of the motion, $m_A|\mathbf{L}_A|^2$")
    _ax.set_title("where each mode's motion lies, atom by atom")
    _ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A3. What changes at 300 K?

    Even in its ground state a mode has a spread in position. Warming a low-frequency mode can increase that spread appreciably. In methanol the lowest mode twists the hydroxyl hydrogen around the C–O axis. Large turns make a straight displacement a poor approximation to rotation.

    The thermal width satisfies $\sigma_k^2=Q_{\mathrm{zp},k}^2(2\bar n_k+1)$, where $\bar n_k$ is the mean number of quanta. The plot shows the width relative to its ground-state value.

    In the following cells, compute thermal occupations and widths, inspect a displaced torsion geometry, then select the other modes for Part B.

    [Detailed equations, settings and checks](#1c384d36)
    """)


@app.cell
def _(
    Oscillator,
    T,
    c_cm,
    constants,
    hydroxyl,
    math,
    np,
    oscillator,
    q_zp_codata,
    v,
    warm,
):
    # A3. What changes at 300 K?
    def nbar_codata(nu_cm1, t):
        # Bose and Einstein's mean number of quanta (science § 2d.3)
        return 1.0 / math.expm1(constants.h * c_cm * nu_cm1 / (constants.k * t))


    order = [m.index_1based for m in v.modes]        # the result's order -- a motion's columns
    sigma_th = {}                                    # each mode's thermal spread at T, from CODATA
    held_at = {}                                     # each mode's mean quanta at T, the toolkit's
    _i300 = v.mode_temperatures_k.index(T)           # the record's own row at 300 K
    print(f"{'mode':>4} {'cm⁻¹':>8} {'sigma/Q_zp':>11} {'mean quanta':>12}")
    for _m in v.modes:
        _d = _m.bind(warm)
        _qzp, _nbar = q_zp_codata(_m.frequency_cm1), nbar_codata(_m.frequency_cm1, T)
        sigma_th[_m.index_1based] = _qzp * math.sqrt(2 * _nbar + 1)
        held_at[_m.index_1based] = _d.mean_quanta
        assert math.isclose(_d.mean_quanta, _nbar, rel_tol=1e-8)
        assert math.isclose(_d.spread_amu12_ang, sigma_th[_m.index_1based], rel_tol=1e-8)
        assert math.isclose(_m.thermal["thermal_spread_amu12_ang"][_i300], sigma_th[_m.index_1based], rel_tol=1e-8)
        assert math.isclose(_m.thermal["mean_quanta"][_i300], _nbar, rel_tol=1e-8)
        # ... and the mode's own oscillator: the same mean quanta, and back from them to the temperature
        assert _m.oscillator == Oscillator(_m.frequency_cm1)
        assert math.isclose(_m.oscillator.bose_einstein_mean_quanta(T), _nbar, rel_tol=1e-8)
        assert math.isclose(_m.oscillator.bose_einstein_temperature(_nbar), T, rel_tol=1e-8)
        print(f"{_m.index_1based:>4} {_m.frequency_cm1:>8.1f} {_d.spread_amu12_ang / _qzp:>11.5f} {_d.mean_quanta:>12.4g}")
    freqs = np.array([m.frequency_cm1 for m in v.modes])
    assert np.allclose(oscillator.bose_einstein_mean_quanta(freqs, T), [held_at[k] for k in order], rtol=1e-12, atol=0)

    torsion = min(v.modes, key=lambda m: m.frequency_cm1)      # the softest mode
    k_t = torsion.index_1based
    # This methanol's contrast, against science § 2e.2's table at 300 K: the torsion holds more quanta
    # than a 500 cm⁻¹ mode does (0.100); no mode from 1000 cm⁻¹ up holds more than a 1000 cm⁻¹ one (0.00833).
    assert held_at[k_t] > nbar_codata(500.0, T)
    assert all(held_at[m.index_1based] <= nbar_codata(1000.0, T) for m in v.modes if m.frequency_cm1 >= 1000.0)
    # ... AND ITS MOTION IS THE HYDROXYL H'S, most of it
    assert int(np.argmax(torsion.motion_share)) == hydroxyl and torsion.motion_share[hydroxyl] > 0.5
    print(f"\nthe torsion: mode {k_t}, {torsion.frequency_cm1:.1f} cm⁻¹, {held_at[k_t]:.3f} mean quanta at {T:g} K; "
          f"{torsion.motion_share[hydroxyl]:.3f} of its motion on the hydroxyl H")
    return freqs, held_at, k_t, nbar_codata, order, sigma_th, torsion


@app.cell
def _(C, O, hydroxyl, math, methyl, np, r0, torsion, warm):
    # Measure the torsion as a change in dihedral angle.
    def _dihedral(p0, p1, p2, p3):
        # the angle between the planes (p0, p1, p2) and (p1, p2, p3), about the axis p1-p2, in degrees
        axis = (p2 - p1) / np.linalg.norm(p2 - p1)
        a, b = p0 - p1, p3 - p2
        a, b = a - (a @ axis) * axis, b - (b @ axis) * axis
        return math.degrees(math.atan2(np.cross(axis, a) @ b, a @ b))


    # Its harmonic width is a model: its three frames' outer nodes (± sqrt(3) sigma), the H-C-O-H dihedral
    # of the methyl H across from the hydroxyl H, and the O-H bond, at frame 0 and at an outer frame
    f3 = torsion.bind(warm).frames(3)
    _anti = max(methyl, key=lambda i: abs(_dihedral(r0[i], r0[C], r0[O], r0[hydroxyl])))
    u_co = (r0[C] - r0[O]) / np.linalg.norm(r0[C] - r0[O])                 # the C-O bond's direction, O to C
    _arm = r0[hydroxyl] - r0[O]
    _radius = float(np.linalg.norm(_arm - (_arm @ u_co) * u_co))           # the hydroxyl H's distance from the C-O axis
    _at = f3.positions_ang[1]                                              # an outer frame, q = +sqrt(3) sigma
    _moved = _at[hydroxyl] - _at[O]
    _turn = math.degrees(math.atan2(np.cross(u_co, _arm) @ _moved, (_arm - (_arm @ u_co) * u_co) @ _moved))
    _oh0, _oh1 = (float(np.linalg.norm(p[hydroxyl] - p[O])) for p in (r0, _at))
    # The dihedral's change from frame 0, wrapped to (-180°, 180°]: a turn across 180° is a small one
    _d0 = _dihedral(r0[_anti], r0[C], r0[O], r0[hydroxyl])
    _twist = -((_d0 - _dihedral(_at[_anti], _at[C], _at[O], _at[hydroxyl]) + 180.0) % 360.0 - 180.0)
    print(f"its outer frames (q = ±{f3.q_amu12_ang[1, 0]:.4f} amu½·Å) twist the H-C-O-H dihedral by "
          f"{_twist:+.1f}° from its {_d0:.1f}° at frame 0 "
          f"-- the hydroxyl H itself turning {abs(_turn):.1f}° about the C-O axis, at {_radius:.3f} Å from it -- and the "
          f"straight line stretches O-H from {_oh0:.3f} to {_oh1:.3f} Å: a hindered rotation, outside the harmonic picture")
    # One photon on it adds one quantum; the energy the mode then holds on average, its mean quanta (2n + 1, B3)
    # times the quantum, against science § 7 item 1's 1 eV mark: it stays under it -- the mark is not a bound
    _photon_t = torsion.bind(warm.add_quantum())
    _e_t = _photon_t.mean_quanta * torsion.oscillator.quantum_ev
    assert _e_t < 1.0
    print(f"one photon on it adds one quantum, {torsion.oscillator.quantum_ev:.3f} eV; the mode then holds {_e_t:.3f} eV "
          f"on average ({_photon_t.mean_quanta:.3f} quanta), under science § 7 item 1's 1 eV mark: a mark, not a bound")
    return f3, u_co


@app.cell
def _(hydroxyl, k_t, np, sigma_th, states, torsion, v):
    # Compare the temperature defaults and choose modes for sampling.
    # A state with no temperature named takes the record's, and says so; each atom's r.m.s. move in it, sigma |L_A|
    _open_t = torsion.bind(states.thermal())
    assert (_open_t.temperature_k, _open_t.temperature_from) == (v.record_temperature_k, "the record's")
    assert np.allclose(_open_t.atom_rms_ang, sigma_th[k_t] * np.linalg.norm(
        torsion.eigenvector_canonical_over_atoms_per_amu12, axis=1), rtol=1e-8, atol=0)
    print(f"states.thermal() on the torsion: {_open_t.words}; the hydroxyl H's r.m.s. move "
          f"{_open_t.atom_rms_ang[hydroxyl]:.3f} Å")

    # The modes the snapshots of part b move (science § 2c.5): every real mode but the torsion
    stiff = v.mode_selection().drop([k_t])
    moving = stiff.final()                           # their numbers, in the result's order
    assert k_t not in moving and len(moving) == len(v.modes) - 1
    print("Part B's snapshots move", stiff)
    return moving, stiff


@app.cell
def _(
    T,
    freqs,
    k_t,
    np,
    order,
    oscillator,
    plt,
    q_zp_codata,
    sigma_th,
    torsion,
    v,
):
    # Cell tags: plot
    # A3. What changes at 300 K?
    _fig, _ax = plt.subplots(figsize=(6.4, 3.8))
    _ratio = [sigma_th[k] / q_zp_codata(v.mode(k).frequency_cm1) for k in order]
    _ax.plot(freqs, _ratio, "o")
    _nu = np.linspace(200.0, 4000.0, 400)
    _ax.plot(_nu, np.sqrt(2 * oscillator.bose_einstein_mean_quanta(_nu, T) + 1), lw=1, label=r"$\sqrt{2\bar n + 1}$ at 300 K")
    _ax.annotate(f"the torsion, mode {k_t} (a model here)", (torsion.frequency_cm1, _ratio[order.index(k_t)]),
                 xytext=(12, -4), textcoords="offset points")
    _ax.set_xlabel(r"frequency (cm$^{-1}$)")
    _ax.set_ylabel(r"$\sigma_T / Q_{\mathrm{zp}}$")
    _ax.set_title("each mode's thermal spread against its zero-point amplitude")
    _ax.legend()
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A4. Identify the C–O stretch

    Project the relative movement of carbon and oxygen onto their bond. The mode with the largest absolute projection changes that length most strongly per unit coordinate. Taking the absolute value makes the assignment independent of the direction chosen for the mode vector.

    In the following cells, rank the modes by this projection and inspect the displacement and energy scales of the selected stretch.

    [Detailed equations, settings and checks](#a2185a08)
    """)


@app.cell
def _(
    C,
    O,
    T,
    held_at,
    infrared_view,
    moving,
    nbar_codata,
    np,
    one_epsilon,
    projected_on_mode,
    r0,
    run_folder,
    u_co,
    v,
):
    # A4. Identify the C–O stretch
    def bond_rate(m):
        # d|R_C - R_O|/dQ = (L_C - L_O) . u_CO, in Å per amu½·Å
        L = m.eigenvector_canonical_over_atoms_per_amu12
        return float((L[C] - L[O]) @ u_co)


    _rates = np.array([bond_rate(m) for m in v.modes])
    # The same rate, two more ways: the bond length's derivative (u on C, -u on O) projected onto each mode ...
    _dR = np.zeros_like(r0)
    _dR[C], _dR[O] = u_co, -u_co
    assert one_epsilon([float(projected_on_mode(_dR, m.eigenvector_canonical_over_atoms_per_amu12)) for m in v.modes], _rates)
    # ... and the bond check's own rate for the C-O bond
    co_bond = v.bonds.index((min(C, O), max(C, O)))
    assert one_epsilon([m.bond_change_per_q_per_amu12[co_bond] for m in v.modes], _rates)

    # Each mode in one direction (engines/vibration.md § 4.5): the first component within 1 % of the
    # largest is positive -- so a run made again states every mode, and every signed number along it, the same way
    def stated_by_the_rule(x):
        for m in x.modes:
            flat = np.asarray(m.eigenvector_canonical_per_amu12).ravel()
            first = int(np.argmax(np.abs(flat) >= 0.99 * np.abs(flat).max()))
            assert flat[first] > 0, (m.index_1based, flat[first])
        return True


    assert stated_by_the_rule(v)
    stretch = v.modes[int(np.argmax(np.abs(_rates)))]
    k_s = stretch.index_1based
    _intensity = next(x.intensity_km_mol for x in infrared_view(run_folder).modes if x.index_1based == k_s)
    qz = stretch.zero_point_amplitude_amu12_ang      # the mode's own -- CODATA's within 1e-8 (A2)
    nbar_s = held_at[k_s]                            # its mean quanta at T, the toolkit's (A3)
    assert nbar_s <= nbar_codata(1000.0, T)          # stiff: science § 2e.2's 1000 cm⁻¹ row or colder
    for _m, _rate in zip(v.modes, _rates):
        print(f"mode {_m.index_1based:>2}, {_m.frequency_cm1:7.1f} cm⁻¹: dR_CO/dQ {_rate:+.4f} Å per amu½·Å")
    print(f"\nthe stiff mode: mode {k_s}, {stretch.frequency_cm1:.1f} cm⁻¹ -- the C-O stretch, infrared "
          f"{_intensity:.1f} km/mol, {nbar_s:.4f} mean quanta at {T:g} K")

    assert k_s in moving                             # one of the modes Part B's snapshots move
    return bond_rate, co_bond, k_s, nbar_s, qz, stated_by_the_rule, stretch


@app.cell
def _(C, O, bond_rate, np, r0, stretch, warm):
    # Measure the bond-length changes after one quantum is added.
    # The harmonic picture, read for it: one photon's energy in the mode against science § 7 item 1's
    # 1 eV mark -- a mark, not a bound (A3's torsion stays under it too) -- and its five frames' largest move and
    # C-O change, printed beside the bond.
    _bond = float(np.linalg.norm(r0[C] - r0[O]))
    _photon_s = stretch.bind(warm.add_quantum())
    _energy = _photon_s.mean_quanta * stretch.oscillator.quantum_ev
    assert _energy < 1.0                             # under the mark
    _f5 = _photon_s.frames(5)
    _change = np.linalg.norm(_f5.positions_ang[:, C] - _f5.positions_ang[:, O], axis=1) - _bond
    _rms = _photon_s.spread_amu12_ang * abs(bond_rate(stretch))
    print(f"one photon on it: {_photon_s.mean_quanta:.4f} quanta, {_energy:.3f} eV in the mode; its five frames move an atom "
          f"{_f5.max_atom_displacement_ang.max():.3f} Å at most and the C-O bond ({_bond:.3f} Å) by "
          f"{np.abs(_change).max():.3f} Å at their farthest, {100 * np.abs(_change).max() / _bond:.0f} % of it, {_rms:.3f} Å r.m.s.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A5. Check how much a straight displacement bends the geometry

    Two atoms moving sideways relative to their bond can end up farther apart even when the first-order change in length is zero. The difference between the actual and first-order changes measures this geometric effect. Compare it with the bond’s ground-state width to judge its size.

    For a bond of length $d$, compare the measured change $d(Q)-d(0)$ with the tangent prediction $Q\,d'(0)$. Their difference measures the effect of using a straight displacement at finite amplitude.

    In the following cells, identify bonded pairs, calculate their first-order changes and widths, then compare the torsion and stretch over their displaced frames.

    [Detailed equations, settings and checks](#30d5f68b)
    """)


@app.cell
def _(O, el, hydroxyl, np, one_epsilon, q_zp_codata, r0, v):
    # A5. Check how much a straight displacement bends the geometry
    # The bonds, by the vibration's rule: closer than 1.2 x the sum of the two covalent radii
    # (Cordero et al. 2008, Dalton Trans. 2832 -- the table ASE carries: H 0.31, C 0.76, O 0.66 Å)
    _covalent = {"H": 0.31, "C": 0.76, "O": 0.66}
    _mine = tuple((a, b) for a in range(len(el)) for b in range(a + 1, len(el))
                  if np.linalg.norm(r0[a] - r0[b]) < 1.2 * (_covalent[el[a]] + _covalent[el[b]]))
    assert _mine == v.bonds
    e_ab = np.array([(r0[a] - r0[b]) / np.linalg.norm(r0[a] - r0[b]) for a, b in v.bonds])
    length = np.array([np.linalg.norm(r0[a] - r0[b]) for a, b in v.bonds])
    # Each mode's change per unit q, s_k = (L_k,a - L_k,b) . e_ab, and EACH BOND'S ZERO-POINT WIDTH
    # sqrt(sum_k s_k^2 Q_zp,k^2)
    rate = np.array([[(m.eigenvector_canonical_over_atoms_per_amu12[a] - m.eigenvector_canonical_over_atoms_per_amu12[b]) @ e
                      for (a, b), e in zip(v.bonds, e_ab)] for m in v.modes])         # (modes, bonds)
    assert one_epsilon([m.bond_change_per_q_per_amu12 for m in v.modes], rate)
    widths = np.sqrt(((rate * np.array([q_zp_codata(m.frequency_cm1) for m in v.modes])[:, None]) ** 2).sum(axis=0))
    assert np.allclose(v.bond_zero_point_widths_ang, widths, rtol=1e-8, atol=0)
    bond_names = [f"{el[a]}{a}-{el[b]}{b}" for a, b in v.bonds]
    oh_bond = v.bonds.index((min(O, hydroxyl), max(O, hydroxyl)))
    # This molecule's: its calculation repeats along no axis, so each bond's partner is itself, no image
    assert v.engine_axis_kinds == ("isolated",) * 3 and not np.asarray(v.bond_images_ang).any()
    print("the bonds:", ", ".join(f"{n} {r:.4f} Å (width {wd:.4f})" for n, r, wd in zip(bond_names, length, widths)))
    return bond_names, e_ab, length, oh_bond, rate, widths


@app.cell
def _(e_ab, f3, length, np, one_epsilon, rate, stretch, torsion, v, warm):
    # Reconstruct the change in every bond from the displaced positions.
    def _checked(m, frames):
        # a mode's own frames' bond check, every number rebuilt from the geometry: the change from each
        # frame's positions, the first-order part s q, the straight-line stretch the exact rest
        bs = frames.bond_stretches
        q = frames.q_amu12_ang[:, 0]
        k = m.index_1based - 1
        at = frames.positions_ang
        change = np.array([[np.linalg.norm(p[a] - p[b]) for a, b in v.bonds] for p in at]) - length
        first = q[:, None] * rate[k][None, :]
        across = np.array([np.linalg.norm((m.eigenvector_canonical_over_atoms_per_amu12[a]
                                           - m.eigenvector_canonical_over_atoms_per_amu12[b]) - rt * e)
                           for (a, b), rt, e in zip(v.bonds, rate[k], e_ab)])
        exact = np.sqrt((length + q[:, None] * rate[k]) ** 2 + (q[:, None] * across) ** 2) - length - first
        assert np.allclose(bs.change_ang, change, rtol=0, atol=1e-12)
        assert np.allclose(bs.first_order_ang, first, rtol=0, atol=1e-12)
        assert np.allclose(bs.straight_line_stretch_ang, exact, rtol=0, atol=1e-12) and (exact >= -1e-15).all()
        assert one_epsilon(bs.zero_point_width_ang, v.bond_zero_point_widths_ang)
        over = bs.straight_line_stretch_ang / np.asarray(bs.zero_point_width_ang)
        assert bs.largest == np.unravel_index(np.argmax(over), over.shape) and bs.beyond == (over.max() > 1.0)
        assert bool(bs.said) == bs.beyond
        return bs, over


    bs_t, _over_t = _checked(torsion, f3)
    bs_s, over_s = _checked(stretch, stretch.bind(warm).frames(3))
    return bs_s, bs_t, over_s


@app.cell
def _(
    O,
    bs_s,
    bs_t,
    co_bond,
    e_ab,
    f3,
    hydroxyl,
    length,
    np,
    oh_bond,
    one_epsilon,
    over_s,
    states,
    torsion,
    widths,
):
    # Compare outer frames for the torsion and the C–O stretch.
    # This methanol's, at 300 K: the torsion's outer frames stretch O-H past its width, all of it straight line
    # -- its first-order part zero by the molecule's mirror, to the pattern's own symmetry (4e-5 of it, A6);
    # the C-O stretch's change of C-O is all first order, and nothing passes a width
    assert bs_t.largest[1] == oh_bond and bs_t.beyond
    assert abs(bs_t.first_order_ang[1, oh_bond]) < 1e-4 * bs_t.straight_line_stretch_ang[1, oh_bond]
    assert not bs_s.beyond and bs_s.said == ()
    _oh_relative_shape = (torsion.eigenvector_canonical_over_atoms_per_amu12[hydroxyl]
                          - torsion.eigenvector_canonical_over_atoms_per_amu12[O])
    _oh_transverse_shape = _oh_relative_shape - (_oh_relative_shape @ e_ab[oh_bond]) * e_ab[oh_bond]
    print(f"\nthe torsion's outer frame: O-H {bs_t.change_ang[1, oh_bond]:+.4f} Å, of it first order "
          f"{bs_t.first_order_ang[1, oh_bond]:+.4f}, straight line {bs_t.straight_line_stretch_ang[1, oh_bond]:.4f} "
          f"(q^2 |dL_perp|^2 / 2r gives {f3.q_amu12_ang[1, 0] ** 2 * np.linalg.norm(_oh_transverse_shape) ** 2 / (2 * length[oh_bond]):.4f} to second order)")
    print(" ", bs_t.said[0])
    print(f"the C-O stretch's outer frame: C-O {bs_s.first_order_ang[1, co_bond]:+.4f} Å first order, its largest "
          f"straight-line stretch {over_s.max():.2f} widths -- the line, with nothing said:\n ", bs_s.words)

    # The width does not depend on the temperature: at 0 K the frames reach less far, the width is the same --
    # and on this methanol the torsion's outer frames stay within it
    _cold = torsion.bind(states.thermal(temperature_k=0.0)).frames(3).bond_stretches
    assert one_epsilon(_cold.zero_point_width_ang, bs_t.zero_point_width_ang)
    assert not _cold.beyond and _cold.said == ()
    print(f"at 0 K the torsion's outer frames stretch O-H {_cold.straight_line_stretch_ang[1, oh_bond]:.4f} Å, "
          f"{_cold.straight_line_stretch_ang[1, oh_bond] / widths[oh_bond]:.2f} widths: nothing said")


@app.cell
def _(co_bond, k_s, k_t, np, oh_bond, plt, stretch, torsion, warm, widths):
    # Cell tags: plot
    # A5. Check how much a straight displacement bends the geometry
    _fig, (_ax, _bx) = plt.subplots(1, 2, figsize=(11.0, 3.9))
    for _axis, _m, _bond_i, _title in ((_ax, torsion, oh_bond, f"O-H along the torsion (mode {k_t})"),
                                       (_bx, stretch, co_bond, f"C-O along the C-O stretch (mode {k_s})")):
        _out = max(abs(_m.bind(warm).frames(7).q_amu12_ang[:, 0]))
        _qs = np.linspace(-1.15 * _out, 1.15 * _out, 201)
        _line = _m.bond_stretches(_qs)
        _axis.plot(_qs, _line.change_ang[:, _bond_i], color="C0", lw=5, alpha=0.35, label="the bond's change, r(Q) - r")
        _axis.plot(_qs, _line.first_order_ang[:, _bond_i], "--", color="C1", label="its first-order part, sQ")
        _axis.plot(_qs, _line.straight_line_stretch_ang[:, _bond_i], ":", color="C3", lw=2, label="the straight-line stretch, the rest")
        _axis.axhspan(-widths[_bond_i], widths[_bond_i], color="0.85", label="± the bond's zero-point width")
        for _nodes, _mark in ((3, "o"), (5, "s"), (7, "^")):
            _q_out = max(_m.bind(warm).frames(_nodes).q_amu12_ang[:, 0])
            _axis.plot([_q_out], [_m.bond_stretches([_q_out]).change_ang[0, _bond_i]], _mark, color="k", ms=6,
                       label=f"the outer frame of {_nodes}, 300 K")
        _axis.set_xlabel(r"$Q$ (amu½·Å)")
        _axis.set_ylabel("Å")
        _axis.set_title(_title, fontsize=10)
    _ax.legend(fontsize=7, loc="upper center")
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Geometry frame for the displacement figure

    The snapshot plot resolves motion in and out of methanol’s molecular plane. Define that plane directly from the reference geometry here, so the main sampling example does not depend on the optional optical-analysis cells.
    """)


@app.cell
def _(O, hydroxyl, np, r0, u_co):
    normal = np.cross(u_co, r0[hydroxyl] - r0[O])
    normal /= np.linalg.norm(normal)
    return (normal,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="cell-37"></a>
    # Part B — How accurately can frames reproduce a known average?

    Part A identified a C–O stretch and showed why the linear displacement model is questionable for the soft torsion. We now hold the torsional coordinate at zero and sample the selected higher-frequency modes at 300 K. We compare that ensemble with one in which the stretch has absorbed one quantum.

    Use the dimensionless response $X(\mathbf Q)=\exp(\sum_k a_k Q_k)$ because its exact mean can be calculated for both ensembles. B1 derives the benchmark. B2–B4 check the sampled coordinates and geometries. B5–B7 measure uncertainty and the change between states. B8–B9 are in the software appendix because they concern saving and reopening frames. B10 closes the example by integrating one mode with weighted nodes.
    """)


@app.cell
def _(plt):
    # Cell tags: plot
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    _fig, _ax = plt.subplots(figsize=(11.0, 2.6))
    _ax.set_xlim(0, 12)
    _ax.set_ylim(0, 2.5)
    _ax.axis("off")

    _steps = [
        (0.15, "Choose the state", "Thermal background or\none quantum added", "#e8f1fb"),
        (3.15, "Predict the mean", "Independent-mode moments\ngive an exact benchmark", "#e8f5e9"),
        (6.15, "Estimate the mean", "Evaluate the model on\nweighted geometries", "#fff3e0"),
        (9.15, "Compare estimates", "Sampling error and\nchange between states", "#f3e5f5"),
    ]
    for _x, _title, _detail, _color in _steps:
        _box = FancyBboxPatch((_x, 0.55), 2.55, 1.35,
                              boxstyle="round,pad=0.08,rounding_size=0.08",
                              linewidth=1.2, edgecolor="#455a64", facecolor=_color)
        _ax.add_patch(_box)
        _ax.text(_x + 1.275, 1.48, _title, ha="center", va="center", fontsize=11, weight="bold")
        _ax.text(_x + 1.275, 0.98, _detail, ha="center", va="center", fontsize=9)
    for _x0, _x1 in ((2.72, 3.08), (5.72, 6.08), (8.72, 9.08)):
        _ax.add_patch(FancyArrowPatch((_x0, 1.22), (_x1, 1.22), arrowstyle="-|>",
                                      mutation_scale=14, linewidth=1.3, color="#455a64"))
    _ax.set_title("Checking the sampling method against a known answer", fontsize=12, pad=8)
    _fig.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B1. Choose a response with a known average

    A sampling calculation is easiest to assess when the exact answer is available. Here the dimensionless response is an exponential of a weighted sum of coordinates. Opposite displacements can then produce different changes in the response.

    The model is $X(\mathbf Q)=\exp(\sum_k a_k Q_k)$. Each $a_k$ sets how strongly mode $k$ affects the response. For one centered thermal coordinate, $\langle e^{aQ}\rangle=e^{a^2\sigma^2/2}$.

    In the following cells, set the mode coefficients, calculate the response for each frame, then evaluate its exact first and second moments for each state.

    [Detailed equations, settings and checks](#42eb1283)
    """)


@app.cell
def _(bond_rate, k_s, moving, np, sigma_th, stretch):
    # B1. Choose a response with a known average
    # the stretch's 0.6 signed to make X fall as the C-O bond lengthens: c . s_CO < 0 (A4's s_CO)
    _c = {k: (-0.6 * float(np.sign(bond_rate(stretch))) if k == k_s else 0.15 * (-1) ** i)
          for i, k in enumerate(moving)}
    assert _c[k_s] * bond_rate(stretch) < 0
    a = {k: _c[k] / sigma_th[k] for k in moving}
    # Match the local slopes of exp(a Q) and exp(-2 kappa [d(Q) - d(0)]).
    # Their slopes have opposite signs: a = -2 kappa d'(0).
    print(f"the 0.6 on the stretch, read as a decay with the C-O length: 2 kappa = "
          f"{abs(a[k_s] / bond_rate(stretch)):.1f} per Å -- a model's number, not methanol's")


    def linear(q, columns):
        # a . Q at each frame, column by column: the same operations on a snapshot and on its mirror,
        # so the mirror's is exactly minus its own (a matrix product's rounding need not be the same for
        # the two rows)
        out = np.zeros(len(q))
        for i, k in enumerate(columns):
            out = out + q[:, i] * a[int(k)]
        return out


    def X(s):
        # the model response at each frame of a set -- frame 0 first, one value per frame
        return np.exp(linear(s.q_amu12_ang, s.mode_index_1based))

    return X, a, linear


@app.cell
def _(a, math, np, q_zp_codata, sigma_th, special, v):
    # Construct oscillator level populations for the three preparation rules.
    def thermal_list(nbar, levels=600):
        n = np.arange(levels)
        return nbar ** n / (nbar + 1.0) ** (n + 1)


    def added(p):      # a quantum added (science § 2e.2): p'_n = n p_(n-1) / (<n> + 1)
        q = np.arange(len(p) + 1) * np.concatenate([[0.0], p])
        return q / q.sum()


    def removed(p):    # a quantum removed (science § 2e.2): p'_n = (n + 1) p_(n+1) / <n>
        q = np.arange(1, len(p)) * p[1:]
        return q / q.sum()


    def thermal_mgf(k, power=1.0):
        # <exp(power a_k Q_k)> in the thermal state: exp(power^2 a^2 sigma^2 / 2) (science § 2b.5)
        return math.exp((power * a[k] * sigma_th[k]) ** 2 / 2)


    def list_mgf(p, k, power=1.0):
        # <exp(power a_k Q_k)> for a list p_n: science § 2b.5's n-quanta row summed over science § 2e.1's
        # list, sum_n p_n e^(lambda^2/2) L_n(-lambda^2), lambda = power a Q_zp
        lam = power * a[k] * q_zp_codata(v.mode(k).frequency_cm1)
        n = np.arange(len(p))
        return float(np.sum(p * math.exp(lam ** 2 / 2) * special.eval_laguerre(n, -lam ** 2)))

    return added, list_mgf, removed, thermal_list, thermal_mgf


@app.cell
def _(
    T,
    added,
    k_s,
    list_mgf,
    math,
    moving,
    nbar_codata,
    stretch,
    thermal_list,
    thermal_mgf,
):
    # Multiply the single-mode averages because the selected coordinates are independent.
    def _molecule(apart=None, power=1.0):
        # <X^power> over the motion: every mode it moves thermal, the stretch in the list `apart` when given
        out = 1.0
        for k in moving:
            out *= list_mgf(apart, k, power) if (k == k_s and apart is not None) else thermal_mgf(k, power)
        return out


    def pair_var(mean, mean_sq):
        # the variance of a mirrored pair's mean, X(Q) X(-Q) = 1
        return (mean_sq + 1) / 2 - mean ** 2


    photon_list = added(thermal_list(nbar_codata(stretch.frequency_cm1, T)))   # one photon on the stretch
    # Mehler: the thermal list's form is the bell curve's, term by term (science § 2d.3), within science
    # § 2e.6's one epsilon
    assert math.isclose(list_mgf(thermal_list(nbar_codata(stretch.frequency_cm1, T)), k_s), thermal_mgf(k_s), rel_tol=1e-12)
    mean_th, mean2_th = _molecule(), _molecule(power=2.0)
    mean_ph, mean2_ph = _molecule(photon_list), _molecule(photon_list, power=2.0)
    print(f"<X>, every mode it moves thermal:          {mean_th:.6f}")
    print(f"<X>, one photon on the C-O stretch:        {mean_ph:.6f}")
    print(f"a pair mean's variance (thermal, photon):  {pair_var(mean_th, mean2_th):.5f}, {pair_var(mean_ph, mean2_ph):.5f}")
    return mean2_ph, mean2_th, mean_ph, mean_th, pair_var, photon_list


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B2. Check what positions the sampler draws

    A probability density predicts how often draws should fall in each interval. Both the histogram and its width should agree with the chosen state as the sample grows.

    In the next cell, draw 4,000 coordinates for each state, check the second moment and overlay each predicted density on its histogram.

    [Detailed equations, settings and checks](#6aa664be)
    """)


@app.cell
def _(SEED, k_s, math, np, plt, qz, sampling, special, states, stretch, warm):
    # Cell tags: plot
    # B2. Check what positions the sampler draws
    _N1 = 4000
    sigma_s = stretch.bind(warm).spread_amu12_ang    # the mode's own thermal spread
    _fig, _axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for _ax, (_chain, _name, _m2, _m4) in zip(_axes, (
            (warm, "thermal at 300 K", sigma_s ** 2, 3 * sigma_s ** 4),
            (states.level(2), "two quanta exactly", 5 * qz ** 2, 3 * 13 * qz ** 4))):
        _d = stretch.bind(_chain)
        _q = _d.draw(_N1, seed=SEED)
        _z = sampling.normal_stream((SEED, k_s, 0), _N1)
        assert np.allclose(_d.distribution.cdf(_q), special.ndtr(_z), rtol=0, atol=1e-9)
        assert abs(np.mean(_q ** 2) - _m2) < 5 * math.sqrt((_m4 - _m2 ** 2) / _N1)
        assert math.isclose(_d.distribution.moment(4), _m4, rel_tol=1e-12)
        _xs = np.linspace(-4.5 * math.sqrt(_m2), 4.5 * math.sqrt(_m2), 400)
        _ax.hist(_q, bins=60, density=True, alpha=0.45, label=f"{_N1} draws")
        _ax.plot(_xs, _d.distribution.pdf(_xs), label="its density")
        _ax.set_title(f"mode {k_s}: {_name}")
        _ax.set_xlabel(r"$Q$ (amu½·Å)")
        print(f"{_name}: <Q^2> {np.mean(_q ** 2):.6f} against {_m2:.6f}; <Q^4> {_d.distribution.moment(4):.4e}")
    _axes[0].legend()
    plt.tight_layout()
    plt.show()
    return (sigma_s,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B3. Equal widths can hide different distributions

    Exactly one quantum and a thermal mixture with one quantum on average have the same mean squared displacement. They give different probabilities near the center and in the tails. Adding a quantum to an initially thermal mode gives a third preparation.

    In the following cells, compare the densities and three-point quadrature rules, then calculate how adding or removing a quantum changes the level populations.

    [Detailed equations, settings and checks](#ee441058)
    """)


@app.cell
def _(
    added,
    math,
    nbar_s,
    np,
    one_epsilon,
    qz,
    removed,
    states,
    stretch,
    thermal_list,
    warm,
):
    # B3. Equal widths can hide different distributions
    one = stretch.bind(states.level(1))
    mean1 = stretch.bind(states.thermal(mean_quanta=1))
    photon = stretch.bind(warm.add_quantum())
    x1, wt1 = one.distribution.gauss_rule(3)
    xm, wtm = mean1.distribution.gauss_rule(3)
    assert one_epsilon(x1 / qz, [-math.sqrt(5), 0.0, math.sqrt(5)])
    assert one_epsilon(wt1, [0.3, 0.4, 0.3])
    assert one_epsilon(xm / qz, [-3.0, 0.0, 3.0])
    assert one_epsilon(wtm, [1 / 6, 2 / 3, 1 / 6])
    for _d in (one, mean1):
        assert math.isclose(_d.distribution.moment(2), 3 * qz ** 2, rel_tol=1e-12)
    assert math.isclose(photon.mean_quanta, 2 * nbar_s + 1, rel_tol=1e-12)
    assert math.isclose(photon.state.populations[1], 1 / (nbar_s + 1) ** 2, rel_tol=1e-12)
    print(photon.words)
    print(f"  mean quanta {photon.mean_quanta:.4f} = 2 n + 1; in level 1: {photon.state.populations[1]:.4f} = 1/(n + 1)^2")

    # Use a common initial occupation to compare addition and removal events.
    _at_one = states.thermal(mean_quanta=1.0)
    events = {
        "one quantum added": (_at_one.add_quantum(), added(thermal_list(1.0)), 3.0),
        "one removed (anti-Stokes)": (_at_one.remove_quantum(), removed(thermal_list(1.0)), 2.0),
        "added, then removed": (_at_one.add_quantum().remove_quantum(), removed(added(thermal_list(1.0))), 10 / 3),
    }
    for _name, (_chain, _mine, _mean) in events.items():
        _st = stretch.bind(_chain).state
        _n = min(len(_st.populations), len(_mine))
        # within the one epsilon of the list's size: its chances sum to 1
        assert np.allclose(_st.populations[:_n], _mine[:_n], rtol=0, atol=1e-12), _name
        assert math.isclose(_st.mean_quanta, _mean, rel_tol=1e-12), _name
        print(f"{_name:>28}: {np.round(_st.populations[:5], 4)}  mean {_st.mean_quanta:.4f}")
    return events, mean1, one, photon, wt1, wtm, x1, xm


@app.cell
def _(events, k_s, mean1, np, one, photon, plt, qz, wt1, wtm, x1, xm):
    # Cell tags: plot
    # B3. Equal widths can hide different distributions
    _xs = np.linspace(-6 * qz, 6 * qz, 600)
    _fig, (_ax, _bx) = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for _d, _label, _style in ((one, "level(1)", "-"), (mean1, "thermal, 1 mean quantum", "-"),
                               (photon, "one photon on the C-O stretch", "--")):
        _ax.plot(_xs / qz, _d.distribution.pdf(_xs) * qz, _style, label=_label)
    for _x, _wt, _colour in ((x1, wt1, "C0"), (xm, wtm, "C1")):
        _ax.vlines(_x / qz, 0, _wt * 0.5, colors=_colour, lw=3, alpha=0.6)
    _ax.set_xlabel(r"$Q / Q_{\mathrm{zp}}$")
    _ax.set_ylabel("density (bars: each rule's weights, halved)")
    _ax.set_title(f"mode {k_s}: two kinds of quanta, and a photon")
    _ax.legend(fontsize=8)
    for _i, (_name, (_chain, _mine, _mean)) in enumerate(events.items()):
        _bx.bar(np.arange(8) + (_i - 1) * 0.27, _mine[:8], width=0.27, label=f"{_name} ({_mean:.3g})")
    _bx.set_xlabel("quanta $n$")
    _bx.set_ylabel("$p_n$")
    _bx.set_title("events on a thermal mode of 1 mean quantum")
    _bx.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### From one coordinate to all selected modes

    The preceding histograms describe the C–O coordinate. When several modes move at once, a single atom receives a vector displacement from each of them. B4 checks whether those contributions give the predicted spread in atomic positions.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B4. Turn simultaneous mode displacements into a molecular snapshot

    Each atom moves by the sum of its contributions from the selected modes. The spread of these displacements across many snapshots measures both how far the atom moves and which directions tend to vary together.

    In the following cells, compare each atom’s measured covariance with the mode prediction, draw one snapshot from two directions, then inspect the distribution of bond distortions.

    [Detailed equations, settings and checks](#cd17c63a)
    """)


@app.cell
def _(SEED, moving, np, sigma_th, stiff, v, warm):
    # B4. Turn simultaneous mode displacements into a molecular snapshot
    snaps = v.motion(warm, modes=stiff).sample(4000, seed=SEED, antithetic=False)
    assert list(snaps.mode_index_1based) == moving
    N3 = snaps.samples
    _worst, measured, expected = 0.0, [], []
    # Compare the measured displacement covariance of each atom with the independent-mode prediction.
    for _atom in range(len(v.masses_amu)):
        _u = snaps.atom_moves_ang[1:, _atom]
        _got = _u.T @ _u / N3                                  # <u u^T>, <u> = 0
        _want = sum(sigma_th[k] ** 2 * np.outer(v.mode(k).eigenvector_canonical_over_atoms_per_amu12[_atom],
                                                v.mode(k).eigenvector_canonical_over_atoms_per_amu12[_atom])
                    for k in moving)
        _se = np.sqrt((np.outer(np.diag(_want), np.diag(_want)) + _want ** 2) / N3)
        _worst = max(_worst, float(np.max(np.abs(_got - _want) / _se)))
        measured += list(_got[np.triu_indices(3)])
        expected += list(_want[np.triu_indices(3)])
    assert _worst < 5.0
    print(f"every atom's covariance, element by element: the worst {_worst:.2f} standard errors off")
    return N3, expected, measured, snaps


@app.cell
def _(N3, el, expected, measured, normal, np, plt, r0, snaps, u_co):
    # Cell tags: plot
    # Draw the same atomic displacements from two viewing directions.
    # Choose the largest displacement among the first forty sampled geometries.
    _f = 1 + int(np.argmax(snaps.max_atom_displacement_ang[1:41]))  # the largest move of the first forty
    _moves = snaps.atom_moves_ang[_f]
    _mover = int(np.argmax(np.linalg.norm(_moves, axis=1)))
    _across = np.cross(normal, u_co)                 # in the mirror plane (A6), across the bond
    _centre = r0.mean(axis=0)
    # Project the same displacement onto two planes so motion along the line of sight remains visible.
    _views_2d = (("seen across the C-O bond", u_co, normal, "along the bond, O to C (Å)"),
                 ("seen along the C-O bond, C in front of O", _across, normal, "across the bond, in the mirror plane (Å)"))
    _marker_size = {"C": 220, "O": 320}              # every other element 90
    _fig = plt.figure(figsize=(8.2, 7.4))
    _grid = _fig.add_gridspec(2, 2)
    _axes = [_fig.add_subplot(_grid[0, 0]), _fig.add_subplot(_grid[0, 1]), _fig.add_subplot(_grid[1, :])]
    _seen = []
    for _ax, (_view, _h_, _up, _xlabel) in zip(_axes, _views_2d):
        _xy = np.column_stack([(r0 - _centre) @ _h_, (r0 - _centre) @ _up])
        _uv = np.column_stack([_moves @ _h_, _moves @ _up])
        _depth = (r0 - _centre) @ np.cross(_h_, _up)
        for _atom in np.argsort(_depth):             # the farthest drawn first, every marker open
            _ax.scatter(*_xy[_atom], s=_marker_size.get(el[_atom], 90), facecolors="none", edgecolors="0.35", zorder=1)
        _groups = []                                 # atoms one behind the other, labelled together
        for _atom in range(len(el)):
            _near = next((g for g in _groups if np.linalg.norm(_xy[g[0]] - _xy[_atom]) < 0.15), None)
            if _near is None:
                _groups.append([_atom])
            else:
                _near.append(_atom)
        for _g in _groups:                           # each label on the side away from its nearest neighbour
            _nearest = min((_xy[b] for b in range(len(el)) if b not in _g), key=lambda q: np.linalg.norm(q - _xy[_g[0]]))
            _away = (_xy[_g[0]] - _nearest) / np.linalg.norm(_xy[_g[0]] - _nearest)
            _ax.annotate(", ".join(f"{el[atom]}{atom}" for atom in _g), _xy[_g[0]], xytext=tuple(11 * _away),
                         textcoords="offset points", fontsize=8, ha="left" if _away[0] >= 0 else "right",
                         va="bottom" if _away[1] >= 0 else "top")
        _ax.axhline(0.0, color="0.6", ls=":", lw=1)
        _ax.quiver(_xy[:, 0], _xy[:, 1], _uv[:, 0], _uv[:, 1], angles="xy", scale_units="xy", scale=0.25, color="C3", zorder=2)
        _ends = np.vstack([_xy, _xy + 4 * _uv])
        _ax.set_xlim(_ends[:, 0].min() - 0.6, _ends[:, 0].max() + 0.6)
        _ax.set_ylim(_ends[:, 1].min() - 0.6, _ends[:, 1].max() + 0.6)
        _ax.set_aspect("equal")
        _ax.set_xlabel(_xlabel)
        _ax.set_ylabel("out of the mirror plane (Å)")
        _ax.set_title(_view, fontsize=9)
        _seen.append(float(np.linalg.norm(_uv[_mover])))
    print(f"snapshot {_f}: every atom's move x4 -- the largest, {el[_mover]}{_mover}'s, "
                 f"{snaps.max_atom_displacement_ang[_f]:.3f} Å: {_seen[0]:.3f} Å of it seen across the bond, "
                 f"{_seen[1]:.3f} Å seen along it (the rest points out of the page); the dotted line, the mirror plane",
                 end="\n")
    _fig.suptitle(f"Snapshot {_f} · displacement arrows magnified four times")
    _bx = _axes[2]
    _bx.plot(expected, measured, "o", ms=3)
    _lim = [min(expected), max(expected)]
    _bx.plot(_lim, _lim, lw=1)
    _bx.set_xlabel(r"$\sum_k \sigma_k^2 L_{k,A} L_{k,A}^T$ (Å$^2$)")
    _bx.set_ylabel(f"over {N3} snapshots (Å$^2$)")
    _bx.set_title("each atom's covariance, every element", fontsize=9)
    plt.tight_layout()
    plt.show()


@app.cell
def _(N3, SEED, bond_names, length, moving, np, rate, snaps, stiff, v, warm):
    # B4. Turn simultaneous mode displacements into a molecular snapshot
    # The bond check on the 4000 SNAPSHOTS, rebuilt: each bond's change at each snapshot, from its geometry,
    # less the first-order change of every mode the set moves, sum_k s_k Q_k
    _bs = snaps.bond_stretches
    _geometry = snaps.positions_ang
    _change = np.stack([np.linalg.norm(_geometry[:, a_] - _geometry[:, b_], axis=1) for a_, b_ in v.bonds], axis=1) - length
    _first = snaps.q_amu12_ang @ rate[[k - 1 for k in moving]]                # (frames, bonds)
    assert np.allclose(_bs.first_order_ang, _first, rtol=0, atol=1e-12)
    assert np.allclose(_bs.straight_line_stretch_ang, _change - _first, rtol=0, atol=1e-12)
    assert (_bs.straight_line_stretch_ang >= -1e-15).all()                    # never below zero
    _over = _bs.straight_line_stretch_ang / np.asarray(_bs.zero_point_width_ang)   # (frames, bonds), in widths
    _largest = np.unravel_index(np.argmax(_over), _over.shape)
    assert _bs.largest == _largest and _bs.beyond == (_over.max() > 1.0)
    # Reduce each geometry to its largest scaled bond distortion.
    per_snapshot = _over[1:].max(axis=1)                                       # each snapshot's largest, frame 0 left out
    print(f"{N3} independent snapshots (no mirrored pairs, seed {SEED}, modes {moving[0]} to {moving[-1]}): "
          f"{(per_snapshot > 1).sum()} ({100 * (per_snapshot > 1).mean():.2f} %) stretch a bond past its width; the farthest, "
          f"{bond_names[_largest[1]]} at {_over.max():.2f} widths, is frame {_largest[0]} in the arrays -- the sentence's "
          f"frame {_largest[0] + 1} of {N3 + 1}; the median snapshot's largest {np.median(per_snapshot):.2f}")
    # The line grows with n: mirrored pairs of the same motion and seed at three sizes, each beginning with
    # the smaller's snapshots, so its farthest is at least as far
    print(f"\nthe same motion in mirrored pairs, seed {SEED}:\n{'snapshots':>9} {'beyond a width':>15} {'the farthest':>13} {'median':>7}")
    _grown, _smaller = [], None
    for _n in (64, 512, 4000):
        _s_n = v.motion(warm, modes=stiff).sample(_n, seed=SEED, antithetic=True)
        if _smaller is not None:
            assert np.array_equal(_s_n.q_amu12_ang[:len(_smaller.q_amu12_ang)], _smaller.q_amu12_ang)
        _o = (_s_n.bond_stretches.straight_line_stretch_ang / np.asarray(_s_n.bond_stretches.zero_point_width_ang))[1:].max(axis=1)
        _grown.append((_n, int((_o > 1).sum()), float(_o.max()), float(np.median(_o))))
        _smaller = _s_n
        print(f"{_n:>9} {_grown[-1][1]:>8} ({100 * _grown[-1][1] / _n:.2f} %) {_grown[-1][2]:>12.2f}x {_grown[-1][3]:>7.2f}")
    assert all(a_[2] <= b_[2] for a_, b_ in zip(_grown, _grown[1:]))
    return (per_snapshot,)


@app.cell
def _(N3, np, per_snapshot, plt):
    # Cell tags: plot
    # B4. Turn simultaneous mode displacements into a molecular snapshot
    _fig, _ax = plt.subplots(figsize=(6.8, 3.6))
    _ax.hist(per_snapshot, bins=80, color="C0", alpha=0.7)
    _ax.axvline(1.0, color="C3", lw=1.5, label="one zero-point width: the sentence")
    _ax.axvline(np.median(per_snapshot), color="k", ls=":", lw=1, label=f"the median, {np.median(per_snapshot):.2f}")
    _ax.set_yscale("log")
    _ax.set_xlabel("each snapshot's largest straight-line stretch, in its bond's zero-point widths")
    _ax.set_ylabel("snapshots")
    _ax.set_title(f"the bond check over {N3} snapshots of the stiff modes, 300 K", fontsize=10)
    _ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B5. How many snapshots give a reliable mean?

    A finite sample fluctuates around the exact model average. For mirrored samples, each pair supplies one independent observation. Use the variation between pair means to estimate the uncertainty.

    For $M$ independent mirrored pairs, form $Y_j=[X(\mathbf Q_j)+X(-\mathbf Q_j)]/2$. The standard error is $s_Y/\sqrt M$, where $s_Y$ is the sample standard deviation across pair means.

    In the next cell, increase the sample count, compute the mean and its standard error at each size, then compare them with the analytic benchmark.

    [Detailed equations, settings and checks](#5806b95c)
    """)


@app.cell
def _(
    SEED,
    X,
    k_s,
    math,
    mean2_ph,
    mean_ph,
    np,
    pair_var,
    photon,
    plt,
    stiff,
    v,
    warm,
):
    # Cell tags: plot
    # B5. How many snapshots give a reliable mean?
    motion = v.motion(warm, modes=stiff).with_mode(k_s, warm.add_quantum())
    print("set apart:", motion.set_apart_modes)
    _var_ph = pair_var(mean_ph, mean2_ph)
    _Ns = [2 ** j for j in range(4, 14)]
    # Collect one estimate and one error bar for each sample size.
    _rows_n = []
    for _N in _Ns:
        _s = motion.sample(_N, seed=SEED, antithetic=True)
        _col = list(_s.mode_index_1based).index(k_s)
        assert np.array_equal(_s.q_amu12_ang[1::2, _col], photon.draw(_N // 2, seed=SEED))
        _est = _s.standard_error(X(_s))
        _known = math.sqrt(_var_ph / (_N / 2))              # the pair means' error, before the draw
        assert abs(_est.value - mean_ph) <= 5 * _known, (_N, _est.value, mean_ph, _known)
        _rows_n.append((_N, _est.value, _est.error, _known))
        print(f"N {_N:>5}: {_est.value:.5f} ± {_est.error:.5f}  (known before the draw: ± {_known:.5f})")
    # The error the set states is its pair means' spread: at the largest set, their variance against the
    # closed form within five of its own standard errors.
    _x = X(_s)[1:]
    _pm = (_x[0::2] + _x[1::2]) / 2
    _dev = (_pm - _pm.mean()) ** 2
    assert abs(_est.error ** 2 * len(_pm) - _var_ph) < 5 * _dev.std() / math.sqrt(len(_pm))

    _fig, _ax = plt.subplots(figsize=(6.4, 3.8))
    _n_, _val, _err, _kn = map(np.array, zip(*_rows_n))
    _ax.errorbar(_n_, _val, yerr=_err, fmt="o", capsize=3, label="the set's average ± its error")
    _ax.fill_between(_n_, mean_ph - 5 * _kn, mean_ph + 5 * _kn, alpha=0.15, label="five errors known before the draw")
    _ax.axhline(mean_ph, color="k", lw=1, label="the closed form")
    _ax.set_xscale("log", base=2)
    _ax.set_xlabel("snapshots $N$ (mirrored pairs)")
    _ax.set_ylabel(r"$\langle X\rangle$")
    _ax.set_title("one photon on the C-O stretch: the average as N grows")
    _ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
    return (motion,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B6. What does a mirrored pair cancel?

    A response that changes sign when all coordinates reverse cancels exactly within each pair. A response that stays the same survives. A general response contains both contributions.

    For example, suppose the property near equilibrium is $P(Q)=P_0+bQ+cQ^2$. Averaging the two evaluations at $Q$ and $-Q$ gives $P_0+cQ^2$. The linear contribution cancels even in a small sample. The quadratic contribution still varies with the magnitude of the draw. For a purely even property such as $Q^2$, the mirror repeats the first value, so independent draws give better precision at the same number of property evaluations.

    In the next cell, split each pair into its mean and half-difference and compare the measured variation of each component with its prediction.

    [Detailed equations, settings and checks](#b1ce811b)
    """)


@app.cell
def _(
    SEED,
    linear,
    math,
    mean2_th,
    mean_th,
    np,
    pair_var,
    plt,
    stiff,
    v,
    warm,
):
    # Cell tags: plot
    # B6. What does a mirrored pair cancel?
    _s5 = v.motion(warm, modes=stiff).sample(8192, seed=SEED, antithetic=True)
    _q = _s5.q_amu12_ang
    assert np.array_equal(_q[1::2], -_q[2::2])                # each snapshot, then its mirror
    _odd = linear(_q, _s5.mode_index_1based)                  # a . Q
    _even = _odd ** 2                                         # (a . Q)^2
    assert _s5.standard_error(_odd).value == 0.0              # an odd response averages to zero, exactly
    _po, _pe = _s5.parts(_odd), _s5.parts(_even)
    assert _po.even == 0.0 and _po.odd > 0.0
    assert _pe.odd == 0.0 and _pe.even > 0.0
    _x5 = np.exp(_odd)
    assert np.allclose(_x5[1::2] * _x5[2::2], 1.0, rtol=1e-12, atol=0)
    _px = _s5.parts(_x5)
    # Separate the part shared by a mirrored pair from the part that changes sign.
    _pm, _half = (_x5[1::2] + _x5[2::2]) / 2, (_x5[1::2] - _x5[2::2]) / 2
    for _got, _closed, _y, _name in ((_px.even ** 2, pair_var(mean_th, mean2_th), _pm, "even"),
                                     (_px.odd ** 2, (mean2_th - 1) / 2, _half, "odd")):
        _dev = (_y - _y.mean()) ** 2
        assert abs(_got - _closed) < 5 * _dev.std() / math.sqrt(len(_y)), _name
        print(f"X's {_name} part, its variance: {_got:.5f} against {_closed:.5f}")
    print(f"a . Q: even part {_po.even}, odd part {_po.odd:.4f};  (a . Q)^2: even {_pe.even:.4f}, odd {_pe.odd}")

    _fig, (_ax, _bx) = plt.subplots(1, 2, figsize=(10.4, 3.8))
    _ax.loglog(_x5[1::2][:2000], _x5[2::2][:2000], ".", ms=2, label="pairs")
    _t_ = np.logspace(-1, 1, 50)
    _ax.loglog(_t_, 1 / _t_, lw=1, label=r"$X(Q)\,X(-Q) = 1$")
    _ax.set_xlabel(r"$X(Q)$")
    _ax.set_ylabel(r"$X(-Q)$")
    _ax.set_title("a mirrored pair of the model response")
    _ax.legend(fontsize=8)
    _bx.hist(_pm, bins=80, alpha=0.5, density=True, label="pair means (even part)")
    _bx.hist(_half, bins=80, alpha=0.5, density=True, label="half-differences (odd part)")
    _bx.set_xlabel("value")
    _bx.set_title("parts: where the spread lies")
    _bx.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Same budget, two sampling choices

    Use 100 thermal frames of the C–O stretch. Write its coordinate in units of its thermal width, $z=Q/\sigma$, so $z$ is a standard normal variable. Compare two dimensionless model properties. Both have exact mean 1 because $\langle z\rangle=0$ and $\langle z^2\rangle=1$.

    * For $4z+z^2$, the mirror cancels the large linear term while retaining the quadratic term.
    * For $z^2$, both frames in a pair give the same value. At this budget, pairing leaves only 50 independent squared displacements.

    The table gives the sample mean, its estimated standard error (SE), and the theoretical SE for repeated runs of this size. The unpaired per-frame variances are 18 and 2 respectively. Both pair means reduce to $z^2$, with variance 2.
    """)


@app.cell
def _(SEED, k_s, math, sigma_th, v, warm):
    budget = 100
    stretch_motion = v.motion(warm, modes=[k_s])
    def compare_b6(seed, mirrored):
        """Return the mean, estimated SE and theoretical SE for each property."""
        rows = {}
        # Use the same seed and count only the 100 sampled frames in the budget.
        frames_b6 = stretch_motion.sample(budget, seed=seed, antithetic=mirrored)
        z_b6 = frames_b6.q_amu12_ang[:, 0] / sigma_th[k_s]

        # Keep the zero-weight reference row for the frame-aware estimator.
        for label, values, variance in (("4z + z²", 4*z_b6 + z_b6**2, 18),
                                        ("z²", z_b6**2, 2)):
            estimate = frames_b6.standard_error(values)
            # Independent units are individual draws or the means of mirrored pairs.
            expected_se = math.sqrt(2 / (budget // 2) if mirrored else variance / budget)
            rows[label] = (estimate.value, estimate.error, expected_se)
        return rows


    print(f"{'property':<10} {'antithetic':<11} {'mean':>8} {'est. SE':>9} {'theory SE':>10}")

    for _mirrored in (False, True):
        for _label, (_mean, _error, _theory) in compare_b6(SEED, _mirrored).items():
            print(f"{_label:<10} {str(_mirrored):<11} {_mean:8.4f} {_error:9.4f} {_theory:10.4f}")
    return (compare_b6,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Read across each property.** Pairing reduces the theoretical SE for the mixed response by more than half. For the even response it increases the theoretical SE by a factor of $\sqrt{2}$. The mean from one seed can land closer to 1 by chance under either design. Precision describes how much that mean would vary across repeated runs.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How much do the means vary across seeds?

    Repeat the same 100-frame calculation with 100 successive seeds. Within each repeat, both sampling methods use the same seed so they can be compared side by side. Each point below is one run’s mean. Its bar extends one estimated standard error above and below it. The first 16 repeats are shown for readability. The table uses all 100.

    Compare the **observed SD** (standard deviation of the 100 means) with the **RMS SE** (square root of the average squared error estimate). Both estimate the spread of a single 100-frame mean. The final column counts how often a one-SE bar includes the exact mean. About 68% is a rough reference when means are approximately normal and their errors are well estimated. Finite samples, skew and chance can shift that fraction.
    """)


@app.cell
def _(SEED, compare_b6, np):
    # Change only the random seed. Each row stores a mean, its SE and the theoretical SE.
    _repeat_count = 100
    repeat_results = {}
    for _paired in (False, True):
        _runs = [compare_b6(SEED + j, _paired) for j in range(_repeat_count)]
        for _property_name in _runs[0]:
            repeat_results[_property_name, _paired] = np.array([run[_property_name] for run in _runs])

    # Check the error estimates against the spread actually seen across runs.
    print("Property   sampling       observed SD   RMS SE   theory SE   within ±1 SE")
    for (_property_name, _paired), _estimates in repeat_results.items():
        _means, _errors, _theory = _estimates.T
        _observed_sd = _means.std(ddof=1)
        _rms_se = np.sqrt(np.mean(_errors**2))
        _hits = np.count_nonzero(np.abs(_means - 1.0) <= _errors)
        _design = "mirrored" if _paired else "independent"
        print(f"{_property_name:<10} {_design:<12} {_observed_sd:10.3f} {_rms_se:8.3f}"
              f" {_theory[0]:10.3f} {_hits:7d}/{_repeat_count}")
    return (repeat_results,)


@app.cell
def _(SEED, np, plt, repeat_results):
    # Cell tags: plot
    # Offset the two markers slightly so both bars remain visible for each seed.
    _shown = 16
    _repeat_axis = np.arange(_shown)
    _fig, _panels = plt.subplots(2, 1, figsize=(8.2, 5.8), sharex=True, constrained_layout=True)
    for _panel, _property_name in zip(_panels, ("4z + z²", "z²")):
        _panel.axhline(1, color="0.25", linestyle="--", label="Exact mean")
        for _paired, _offset, _marker, _design in ((False, -0.14, "o", "Independent"),
                                              (True, 0.14, "s", "Mirrored")):
            _means, _errors, _ = repeat_results[_property_name, _paired][:_shown].T
            _panel.errorbar(_repeat_axis + _offset, _means, yerr=_errors, fmt=_marker,
                            ms=4, capsize=2, label=_design)
        _panel.set(title=_property_name, ylabel="Estimated mean")
    _panels[0].legend(ncol=3, fontsize=9)
    _panels[-1].set_xticks(_repeat_axis)
    _panels[-1].set_xlabel(f"Seed offset from {SEED}")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Read the panels together.** For the mixed response, the linear contributions cancel within each mirrored pair. The mirrored estimates therefore lie closer together across seeds. For the squared response, each mirror repeats its partner’s value, so independent draws cover more distinct magnitudes. The mirrored points coincide numerically across the two panels because both properties have the same pair mean. Use the table to compare spread across panels, which have different vertical scales.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B7. Compare two states using the same draws

    B6 paired opposite displacements within one state to estimate its mean. Here the quantity of interest changes to the difference between two state means. Use the same random inputs for the thermal and excited calculations. Unchanged modes then move together in the two samples. Taking frame-by-frame differences can make the effect of excitation easier to resolve.

    In the next cell, calculate the paired difference, repeat with independent seeds and compare both estimates with the exact change and inspect their standard errors.

    [Detailed equations, settings and checks](#affa53bb)
    """)


@app.cell
def _(SEED, X, k_s, math, mean_ph, mean_th, np, plt, stiff, v, warm):
    # Cell tags: plot
    # B7. Compare two states using the same draws
    _N6 = 2048
    _base = v.motion(warm, modes=stiff).sample(_N6, seed=SEED, antithetic=True)
    _varied = v.motion(warm, modes=stiff).with_mode(k_s, warm.add_quantum()).sample(_N6, seed=SEED, antithetic=True)
    assert np.array_equal(_base.mode_index_1based, _varied.mode_index_1based)
    _other = _base.mode_index_1based != k_s
    assert np.array_equal(_base.q_amu12_ang[:, _other], _varied.q_amu12_ang[:, _other])
    _one_seed = _varied.standard_error(X(_varied) - X(_base))
    _closed = mean_ph - mean_th
    assert abs(_one_seed.value - _closed) <= 5 * _one_seed.error
    # Repeat with independent draws to measure the cost of losing the pairing.
    _apart_seed = v.motion(warm, modes=stiff).with_mode(k_s, warm.add_quantum()).sample(_N6, seed=SEED + 1, antithetic=True)
    _a_, _b_ = _apart_seed.standard_error(X(_apart_seed)), _base.standard_error(X(_base))
    _two_seeds = (_a_.value - _b_.value, math.hypot(_a_.error, _b_.error))
    assert _one_seed.error < _two_seeds[1]
    print(f"the photon's effect, closed form: {_closed:+.5f}")
    print(f"  one seed:  {_one_seed.value:+.5f} ± {_one_seed.error:.5f}")
    print(f"  two seeds: {_two_seeds[0]:+.5f} ± {_two_seeds[1]:.5f}")

    _fig, _ax = plt.subplots(figsize=(6.0, 3.6))
    _ax.errorbar([0, 1], [_one_seed.value, _two_seeds[0]], yerr=[_one_seed.error, _two_seeds[1]], fmt="o", capsize=4)
    _ax.axhline(_closed, color="k", lw=1, label="the closed forms' difference")
    _ax.set_xticks([0, 1], ["one seed", "two seeds"])
    _ax.set_xlim(-0.6, 1.6)
    _ax.set_ylabel(r"$\langle X\rangle_{\mathrm{photon}} - \langle X\rangle_{\mathrm{thermal}}$")
    _ax.set_title(f"the photon's effect from {_N6} snapshots each")
    _ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### From random snapshots to weighted nodes

    B5–B7 used random draws to estimate means and differences between states. Return now to the three-frame idea from the student tutorial. There the property was quadratic. Here the exponential response lets us test what happens when a few weighted positions give only an approximation. B10 isolates the C–O coordinate, increases the number of nodes, and tests what happens if we reuse nodes chosen for another state.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B10. Choose weighted positions for a single mode

    A quadrature rule represents a continuous distribution with a few positions and weights. Five nodes reproduce moments through degree nine for their own distribution. A different state generally needs different nodes and weights.

    In the following cells, check the moments, compare the exponential average at three, five and seven nodes, then compare rebuilding the rule with reusing thermal nodes.

    [Detailed equations, settings and checks](#29590cfe)
    """)


@app.cell
def _(
    a,
    k_s,
    list_mgf,
    math,
    nbar_s,
    np,
    photon_list,
    qz,
    read_frame_set,
    sigma_s,
    stretch,
    thermal_mgf,
    topic_dir,
    warm,
    weights_for_set,
    write_frame_set,
):
    # B10. Choose weighted positions for a single mode
    d_th, d_ph = stretch.bind(warm), stretch.bind(warm.add_quantum())
    # The science's moments, on the mode's own numbers (its spread, Q_zp and mean quanta, CODATA's within
    # 1e-8, A3): (k - 1)!! is 1 for k = 0.


    def _double_factorial(k):
        return math.prod(range(k, 0, -2))


    def _moment_th(k):
        return 0.0 if k % 2 else sigma_s ** k * _double_factorial(k - 1)


    def _moment_ph(k):
        n_ph = 2 * nbar_s + 1                        # the photon's mean quanta (B3)
        return 0.0 if k % 2 else (qz ** k * n_ph ** (k / 2) * _double_factorial(k - 1)
                                  * (nbar_s + (nbar_s + 1) * (k + 1)) / n_ph)


    _wth = write_frame_set(topic_dir("P", "structure") / "methanol-stretch-thermal.xyz", d_th.frames(5))
    _wph = write_frame_set(topic_dir("P", "structure") / "methanol-stretch-photon.xyz", d_ph.frames(5))
    rth, rph = read_frame_set(_wth.path), read_frame_set(_wph.path)
    assert type(rth).__name__ == type(rph).__name__ == "Frames"
    _a_s = a[k_s]
    for _rs, _moment, _closed, _name in ((rth, _moment_th, thermal_mgf(k_s), "thermal"),
                                         (rph, _moment_ph, list_mgf(photon_list, k_s), "one photon")):
        _qs, _ws = _rs.q_amu12_ang[:, 0], _rs.weights
        assert _rs.exact_to_degree == 9
        for _k in range(10):
            _terms = _ws * _qs ** _k
            # science § 2e.6's one epsilon, 1e-12 of the size of what is compared
            assert abs(_terms.sum() - _moment(_k)) <= 1e-12 * max(np.abs(_terms).sum(), abs(_moment(_k)))
        _remainder = sum(abs(_a_s) ** k * (np.sum(np.abs(_ws) * np.abs(_qs) ** k) + abs(_moment(k)))
                         / math.factorial(k) for k in range(10, 80))
        # Symmetry cancels odd powers. Bound the even terms from degree 80 onward
        # by scaling the argument by two: 2**(-k) <= 2**(-80) for k >= 80.
        _exact_cosh_2a = thermal_mgf(k_s, 2) if _name == "thermal" else list_mgf(photon_list, k_s, 2)
        _remainder += 2.0**-80 * (np.abs(_ws) @ np.cosh(2 * _a_s * _qs) + _exact_cosh_2a)
        _got = float(_ws @ np.exp(_a_s * _qs))
        assert abs(_got - _closed) <= _remainder
        print(f"{_name:>10}, its own five frames: {_got:.7f} against {_closed:.7f}")

    # Compare orders for the same state and property, holding everything else fixed.
    print("Absolute error in the one-mode exponential average")
    print("nodes      thermal   quantum-added")
    for _nodes in (3, 5, 7):
        _errors = []
        for _state, _target in ((d_th, thermal_mgf(k_s)), (d_ph, list_mgf(photon_list, k_s))):
            _frames = _state.frames(_nodes)
            _value = _frames.weights @ np.exp(_a_s * _frames.q_amu12_ang[:, 0])
            _errors.append(abs(_value - _target))
        print(f"{_nodes:5d}  {_errors[0]:11.3g}  {_errors[1]:13.3g}")

    qt, qp = rth.q_amu12_ang[:, 0], rph.q_amu12_ang[:, 0]
    pw = d_ph.weights_at(qt, written=rth.weights)
    assert not pw.own and pw.exact_to_degree >= 5
    assert any("beyond the outermost frames" in said for said in pw.said)
    _from_rows = weights_for_set(rth.rows, warm.add_quantum())
    assert np.array_equal(_from_rows.weights, pw.weights) and _from_rows.said == pw.said
    _re_weighted = float(pw.weights @ np.exp(_a_s * qt))
    _own_set = float(rph.weights @ np.exp(_a_s * qp))
    _closed_ph = list_mgf(photon_list, k_s)
    assert abs(_re_weighted - _closed_ph) > abs(_own_set - _closed_ph)
    _own = d_ph.weights_at(qp, written=rph.weights)
    assert _own.own and _own.exact_to_degree == 9 and _own.said == ()
    assert np.allclose(_own.weights, rph.weights, rtol=0, atol=1e-12)
    print(f"the thermal set re-weighted to the photon: {_re_weighted:.7f}, exact to degree {pw.exact_to_degree}")
    print(*pw.said, sep="\n")
    return d_ph, d_th, pw, qp, qt, rph, rth


@app.cell
def _(
    d_ph,
    d_th,
    k_s,
    k_t,
    largest_move,
    math,
    np,
    one_epsilon,
    outermost_move,
    plt,
    pw,
    qp,
    qt,
    qz,
    refused,
    rph,
    rth,
    run_folder,
    sigma_th,
    states,
    stretch,
    torsion,
    tree,
    v,
    warm,
):
    # Cell tags: plot
    # Measure the largest atomic displacement across quadrature nodes.
    # The outermost move, before any set is written -- engines/vibration-frames.md § 4's one formula,
    # |q_out| max_A |L_A|, q_out the outermost frame of the state's own rule; the bound state's own call the same
    _L_s = stretch.eigenvector_canonical_over_atoms_per_amu12
    for _chain, _nodes in ((warm, 3), (warm.add_quantum(), 5)):
        _q_out = np.abs(stretch.bind(_chain).frames(_nodes).q_amu12_ang[:, 0]).max()
        _d_out = outermost_move(run_folder, mode=k_s, chain_or_distribution=_chain, nodes=_nodes)
        assert one_epsilon(_d_out, _q_out * largest_move(_L_s))
        assert one_epsilon(stretch.bind(_chain).outermost_move(_nodes), _d_out)
        print(f"mode {k_s}, {stretch.bind(_chain).words}, {_nodes} frames: the outermost move {_d_out:.4f} Å")
    assert math.isclose(outermost_move(run_folder, mode=k_s, chain_or_distribution=warm),
                        math.sqrt(3) * sigma_th[k_s] * largest_move(_L_s), rel_tol=1e-8)    # sqrt(3) sigma, the bell curve's
    # A state with no temperature named takes the record's: the torsion's three frames
    _d_t = outermost_move(run_folder, mode=k_t, chain_or_distribution=states.thermal())
    assert math.isclose(_d_t, math.sqrt(3) * sigma_th[k_t] * largest_move(torsion.eigenvector_canonical_over_atoms_per_amu12),
                        rel_tol=1e-8)
    print(f"the torsion at the record's {v.record_temperature_k:g} K, three frames: {_d_t:.4f} Å")
    # A folder that is not a run's own, refused by name -- a bare number cannot say which run it read -- naming the
    # run's folder to give
    _said = refused(lambda: outermost_move(run_folder.parent, mode=k_s, chain_or_distribution=warm))
    assert str(run_folder.relative_to(tree)) in _said
    print("refused, the stage's folder:", _said)

    _xs = np.linspace(-6 * qz, 6 * qz, 600)
    _fig, (_ax, _weights_ax) = plt.subplots(2, 1, sharex=True, figsize=(8.4, 5.4), constrained_layout=True)
    _ax.plot(_xs, d_th.distribution.pdf(_xs), label="thermal at 300 K")
    _ax.plot(_xs, d_ph.distribution.pdf(_xs), label="one photon on the C-O stretch")
    _weights_ax.vlines(qt, 0, rth.weights, colors="C0", lw=3, alpha=0.6, label="the thermal set's weights")
    _weights_ax.vlines(qp, 0, rph.weights, colors="C1", lw=3, alpha=0.6, label="the photon set's weights")
    _weights_ax.plot(qt, pw.weights, "kx", ms=7, label="the thermal frames, re-weighted to the photon")
    _weights_ax.set_xlabel(r"$Q$ (amu½·Å)")
    _ax.set_ylabel(r"Density ($1/(\sqrt{\mathrm{amu}}\,\mathrm{Å})$)")
    _weights_ax.set_ylabel("Frame weight")
    _ax.set_title(f"C–O stretch (mode {k_s}): position distributions and quadrature weights")
    _ax.legend(fontsize=8)
    _weights_ax.legend(fontsize=8)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What the checks establish

    The assertions check internal consistency and selected scientific formulas for the two example runs and for the stated harmonic sampling model. They are useful regression checks and worked derivations; they are not experimental validation and do not establish that a harmonic model is adequate for every mode or structure.

    For your own calculation, revisit the molecule-specific assumptions, any imaginary modes, held-atom constraints, and the range of displacements sampled before interpreting averages as physically representative.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="review-supplement-heading"></a>
    # Additional results from the vibration runs

    The methanol and constrained CO₂ runs also contain information about optical response, orbital energies and isotope effects. A13 (export) and B8–B9 (saving and reopening frame sets) are grouped in the software appendix.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Supplement S1 — Optical response, electronic probes, and isotope effects

    These analyses use the same methanol modes to inspect optional observables, electronic properties, and mass changes.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A6. Which modes couple to light?

    An infrared band requires a changing dipole. Raman scattering depends on a changing polarizability, which describes how readily a field distorts the electron cloud. A mode can couple strongly through one mechanism and weakly through the other.

    In the following cells, reconstruct both strengths from the stored response data, apply the activity threshold, then compare the two plots.

    [Detailed equations, settings and checks](#269ac766)
    """)


@app.cell
def _(
    Path,
    amu,
    constants,
    infrared_view,
    json,
    np,
    one_epsilon,
    openable,
    run_folder,
):
    # A6. Which modes couple to light?
    record = json.loads(Path(openable(run_folder)[0]).read_text())
    rows = record["modes"]                                         # the record's rows, as its JSON holds them
    dmu = np.array([r["dipole_derivative_d_per_ang_amu12"] for r in rows])    # D/(Å·amu½)
    ir = np.array([r["ir_intensity_km_mol"] for r in rows])
    raman = np.array([r["raman_activity_a4_amu"] for r in rows])
    print(f"how this run computed them: the infrared by {record['ir_route']}, each atom pushed ±{record['ir_fd_step_ang']} Å; "
          f"the Raman by {record['raman_route']}, ±{record['raman_fd_step_ang']} Å")

    # The prefactor from codata: N_A / (12 eps0 c^2), the dipole in D (1e-21/c C m), per Å, per amu½, in km/mol
    _debye = 1e-21 / constants.c
    _prefactor = constants.N_A / (12 * constants.epsilon_0 * constants.c ** 2) * (_debye / 1e-10) ** 2 / amu / 1e3
    assert abs(_prefactor - 42.2561) < 5e-5                          # 42.2561, CODATA's to its last figure
    assert one_epsilon(ir, 42.2561 * (dmu ** 2).sum(axis=1))
    # The view, nothing held: the orientation average, the record's numbers; its vector in e/amu½, x 4.80320 D/(e Å)
    _view = infrared_view(run_folder)
    e_ang_in_debye = constants.e * 1e-10 / _debye
    assert _view.orientation == "free" and _view.source == "dipole"
    assert one_epsilon([x.intensity_km_mol for x in _view.modes], ir)
    assert np.allclose(np.array([x.dmu_dq_e_per_amu12 for x in _view.modes]) * e_ang_in_debye, dmu, rtol=0, atol=1e-8)
    # ... AND ALONG EACH AXIS, 3 x 42.2561 (e . dmu/dQ)^2: the three axes' mean is the average
    _per_axis = 3 * 42.2561 * dmu ** 2                               # (modes, x y z)
    assert one_epsilon(_per_axis.mean(axis=1), ir)
    return dmu, e_ang_in_debye, ir, raman, record, rows


@app.cell
def _(activity_classes, infrared_view, ir, math, np, raman, rows, run_folder):
    # Apply the activity threshold to each response channel.
    def channel_rule(values, real, floor, share):
        # engines/vibration.md § 6.6, written out: the cut, each mode's verdict, and the widest gap with its word
        values, real = np.asarray(values, dtype=float), np.asarray(real, dtype=bool)
        strongest = values[real].max()
        if strongest <= floor:
            return {"cut": floor, "active": [False] * len(values), "found": "no band"}
        cut = share * strongest
        positive = np.sort(values[values > 0])[::-1] / strongest
        out = {"cut": cut, "active": list(values > cut)}
        if len(positive) < 2:
            return {**out, "found": "one strength"}
        gaps = np.log10(positive[:-1] / positive[1:])
        j = int(np.argmax(gaps))
        middle = math.sqrt(positive[j] * positive[j + 1])
        found = ("no gap" if gaps[j] < 2 else "gap" if middle <= 1e-3 else "gap too high")
        return {**out, "found": found, "decades": float(gaps[j]),
                "between": (positive[j] * strongest, positive[j + 1] * strongest)}


    real = [not r["has_imag"] for r in rows]
    # The classes the record stores are the rule's at the default share, a ten-thousandth
    assert [r["ir_active"] for r in rows] == channel_rule(ir, real, 1e-3, 1e-4)["active"]
    assert [r["raman_active"] for r in rows] == channel_rule(raman, real, 1e-3, 1e-4)["active"]
    for _share in (1e-4, 1e-2, 0.1):
        _mine_ir, _mine_ra = channel_rule(ir, real, 1e-3, _share), channel_rule(raman, real, 1e-3, _share)
        _seen = infrared_view(run_folder, activity_share=_share)
        _classes = activity_classes(rows, activity_share=_share)
        assert [x.ir_active for x in _seen.modes] == [c["ir_active"] for c in _classes] == _mine_ir["active"]
        assert [c["raman_active"] for c in _classes] == _mine_ra["active"]
        assert math.isclose(_seen.cut["cut_km_mol"], _mine_ir["cut"], rel_tol=1e-12) and _seen.cut["share"] == _share
        assert _seen.band["found"] == _mine_ir["found"] and math.isclose(_seen.cut["widest_gap_decades"], _mine_ir["decades"], rel_tol=1e-12)
        assert (_seen.cut["above_gap_km_mol"], _seen.cut["below_gap_km_mol"]) == _mine_ir["between"]
        print(f"share {_share:g}: inactive -- infrared {[k for k, a in enumerate(_mine_ir['active'], 1) if not a]}, "
              f"Raman {[k for k, a in enumerate(_mine_ra['active'], 1) if not a]};  {_seen.cut['words']}")
    return channel_rule, real


@app.cell
def _(O, dmu, el, normal, np, r0, v):
    # Reflect the molecule to classify the symmetry of each mode.
    # The mirror: each mode symmetric or antisymmetric under it, its dipole change in the plane or across it
    _mirror = np.eye(3) - 2 * np.outer(normal, normal)
    _image = [int(np.argmin(np.linalg.norm(r0 - ((r0[i] - r0[O]) @ _mirror + r0[O]), axis=1))) for i in range(len(el))]
    assert max(np.linalg.norm((r0[i] - r0[O]) @ _mirror + r0[O] - r0[_image[i]]) for i in range(len(el))) < 1e-6
    parity = {}
    for _m, _d in zip(v.modes, dmu):
        _L = _m.eigenvector_canonical_over_atoms_per_amu12
        _reflected = np.array([_L[_image[i]] @ _mirror for i in range(len(el))])
        _p = 1 if np.sum(_reflected * _L) > 0 else -1
        assert np.abs(_reflected - _p * _L).max() <= 1e-4 * np.abs(_L).max()
        _across = abs(_d @ normal)
        assert (_across if _p > 0 else np.linalg.norm(_d - (_d @ normal) * normal)) <= 1e-4 * np.linalg.norm(_d)
        parity[_m.index_1based] = _p
    print("symmetric under the mirror (A'):", [k for k, p in parity.items() if p > 0],
          "-- antisymmetric (A''):", [k for k, p in parity.items() if p < 0])
    return (parity,)


@app.cell
def _(freqs, ir, plt, raman):
    # Cell tags: plot
    # A6. Which modes couple to light?
    _fig, _axes = plt.subplots(1, 2, figsize=(11.0, 3.8), sharex=True)
    for _ax, _values, _unit, _name in ((_axes[0], ir, "km/mol", "infrared intensity"),
                                       (_axes[1], raman, "Å$^4$/amu", "Raman activity (PySCF)")):
        for _share, _style in ((1e-4, ":"), (1e-2, "--")):
            _cut = _share * _values.max()
            _ax.axhline(_cut, color="0.4", ls=_style, lw=1, label=f"the cut at a share of {_share:g}")
            _active = _values > _cut
        _ax.vlines(freqs, 1e-3, _values, colors=["C0" if a else "C3" for a in _active], lw=2)
        _ax.plot(freqs, _values, "o", ms=3, color="k")
        for _k, (_f, _y) in enumerate(zip(freqs, _values), 1):
            _ax.annotate(str(_k), (_f, _y), xytext=(2, 3), textcoords="offset points", fontsize=7)
        _ax.set_yscale("log")
        _ax.set_ylim(3e-3, 3 * _values.max())
        _ax.set_xlabel(r"frequency (cm$^{-1}$)")
        _ax.set_ylabel(_unit)
        _ax.set_title(f"{_name}: red, inactive at a hundredth", fontsize=10)
        _ax.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A7. How does the electron cloud respond to a field?

    The polarizability tensor describes the induced dipole for different field directions. Its average measures the overall response. Its directional variation contributes separately to Raman activity.

    In the next cell, resolve the tensor in molecular directions and combine its average and directional variation to recover each mode’s activity.

    [Detailed equations, settings and checks](#3a96fae1)
    """)


@app.cell
def _(channel_rule, math, normal, np, one_epsilon, raman, real, record, u_co):
    # A7. How does the electron cloud respond to a field?
    _alpha = np.asarray(record["equilibrium"]["polarizability_ang3"])
    assert one_epsilon(_alpha, _alpha.T)                            # symmetric
    assert (np.linalg.eigvalsh(_alpha) > 0).all()                    # positive: every field shifts the electrons with it
    _in_plane = (u_co, np.cross(normal, u_co))                       # two directions in the mirror plane
    assert all(abs(normal @ _alpha @ t) <= 1e-12 * np.abs(_alpha).max() for t in _in_plane)
    _mean_alpha = np.trace(_alpha) / 3
    _gamma2 = 0.5 * ((_alpha[0, 0] - _alpha[1, 1]) ** 2 + (_alpha[1, 1] - _alpha[2, 2]) ** 2 + (_alpha[2, 2] - _alpha[0, 0]) ** 2) \
        + 3 * (_alpha[0, 1] ** 2 + _alpha[1, 2] ** 2 + _alpha[2, 0] ** 2)
    # the two invariants do not depend on the axes: the same from the eigenvalues
    _ev = np.linalg.eigvalsh(_alpha)
    assert math.isclose(_gamma2, 0.5 * ((_ev[0] - _ev[1]) ** 2 + (_ev[1] - _ev[2]) ** 2 + (_ev[2] - _ev[0]) ** 2), rel_tol=1e-9)
    print("the polarizability at the relaxed geometry (Å³):\n", np.round(_alpha, 4) + 0.0)  # + 0.0: a zero by symmetry printed unsigned
    print(f"its mean {_mean_alpha:.4f} Å³ and anisotropy gamma {math.sqrt(_gamma2):.4f} Å³; against the measured mean "
          f"3.29 Å³ (CRC Handbook), {_mean_alpha / 3.29:.2f} of it -- def2-SVP has no diffuse functions")
    assert (raman >= 0).all()
    print("Raman activities (Å⁴/amu):", ", ".join(f"{k}: {s:.3g}" for k, s in enumerate(raman, 1)))
    # Each mode's polarizability change, stored whole: its activity Placzek's invariant of it
    for _row, _activity in zip(record["modes"], raman):
        _t = np.asarray(_row["polarizability_derivative_ang2_per_amu12"])
        _a_t = np.trace(_t) / 3
        _g2_t = 0.5 * ((_t[0, 0] - _t[1, 1]) ** 2 + (_t[1, 1] - _t[2, 2]) ** 2 + (_t[2, 2] - _t[0, 0]) ** 2) \
            + 3 * (_t[0, 1] ** 2 + _t[1, 2] ** 2 + _t[2, 0] ** 2)
        assert math.isclose(45 * _a_t ** 2 + 7 * _g2_t, _activity, rel_tol=1e-9)
    _mine_ra = channel_rule(raman, real, 1e-3, 1e-4)
    print(f"the Raman channel at a ten-thousandth: every mode active ({all(_mine_ra['active'])}); "
          f"the widest gap {_mine_ra['decades']:.2f} decades -- {_mine_ra['found']}")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Electronic energies and isotope masses

    A8 follows the electronic energy levels along fixed mode directions. A9 changes the nuclear masses and recomputes the directions themselves.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A8. Follow orbital energies along a mode

    Displacing the nuclei changes the electronic potential. Orbital energies evaluated at opposite displacements show which changes reverse sign and which survive averaging.

    In the following cells, read the electronic results at the mode nodes, weight them by the coordinate distribution, then compare the stretch with the torsion.

    [Detailed equations, settings and checks](#fb4e1d2a)

    In the orbital-energy figure, the tallest weight bar is scaled to the peak of the gray thermal density. Read relative node weights from the bars. The left axis gives the energy shifts in meV.
    """)


@app.cell
def _(
    E_h,
    T,
    constants,
    k_s,
    k_t,
    math,
    nbar_codata,
    np,
    one_epsilon,
    parity,
    q_zp_codata,
    sigma_th,
    special,
    states,
    stretch,
    torsion,
    v,
):
    # A8. Follow orbital energies along a mode
    _x_he, _w_he = special.roots_hermitenorm(3)                      # the standard bell curve's three-point rule
    _w_he = _w_he / _w_he.sum()
    _hartree_cm1 = constants.physical_constants["hartree-inverse meter relationship"][0] / 100.0


    def _close(got, want, rel, where=None):
        # |got - want| <= rel |want|, orbital by orbital, over the orbitals `where` picks (every one when None)
        got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
        keep = np.ones(len(want), dtype=bool) if where is None else np.asarray(where, dtype=bool)
        rel = np.broadcast_to(np.asarray(rel, dtype=float), want.shape)
        return bool((np.abs(got - want)[keep] <= (rel * np.abs(want))[keep]).all())


    for _m in v.modes:
        _p = _m.probe
        _k = _m.index_1based
        # This run's settings: every mode probed, at 300 K -- on a run of your own, skip a mode whose probe is None
        assert _p is not None and _p.temperature_k == T
        _q, _wt = np.asarray(_p.q_amu12_ang), np.asarray(_p.weights)
        _E, _scf = np.asarray(_p.mo_energies_eh), np.asarray(_p.scf_energies_eh)   # (nodes, window), (nodes,)
        _tol = _p.scf_conv_tol_grad
        # The nodes and weights: the bell curve's rule at the mode's own spread, in the set's order (0, +q, -q)
        assert _q[0] == 0.0 and _q[2] == -_q[1]
        assert math.isclose(_q[1], math.sqrt(3) * sigma_th[_k], rel_tol=1e-8)
        assert np.allclose(np.sort(_q / sigma_th[_k]), np.sort(_x_he), rtol=1e-8, atol=0) and one_epsilon(_wt, [2 / 3, 1 / 6, 1 / 6])
        assert one_epsilon(np.sort(_wt), np.sort(_w_he))
        # The marks, the rule written out: degenerate, then reordered, then noise
        _marks = []
        for _i in range(_E.shape[1]):
            if any(abs(_E[0, _i] - _E[0, j]) <= _tol for j in (_i - 1, _i + 1) if 0 <= j < _E.shape[1]):
                _marks.append("degenerate")
            elif any(match[_i] != _i for match in _p.orbital_match[1:]):
                _marks.append("reordered")
            elif abs(_E[1, _i] - _E[2, _i]) <= _tol:
                _marks.append("noise")
            else:
                _marks.append(None)
        assert _marks == _p.marks
        _level = [mk not in ("degenerate", "reordered") for mk in _marks]   # the orbitals whose numbers are one level's
        # The record: the average and the shift the weights give -- stored for every orbital, a view's blank beside a mark
        _average, _shift = _wt @ _E, _wt @ _E - _E[0]
        assert one_epsilon(_p.record["average_eh"], _average) and one_epsilon(_p.record["shift_eh"], _shift)
        assert one_epsilon(np.array(_p.average_eh, dtype=float)[_level], _average[_level])
        assert all(x is None for x, ok in zip(_p.shift_eh, _level) if not ok)
        # The views, from the stored energies -- each within one epsilon of the energies' size, magnified by
        # what a difference of two nearly equal energies loses: kappa, the energies' size over the difference's
        _odd, _even = _E[1] - _E[2], _E[1] + _E[2] - 2 * _E[0]
        _kappa_odd, _kappa_even = (np.abs(_E).max() / np.maximum(np.abs(x), 1e-300) for x in (_odd, _even))
        _slope = _odd / (2 * _q[1])
        _hw = _m.frequency_cm1 / _hartree_cm1                                # the mode's quantum, Eh
        _qz_k = _m.zero_point_amplitude_amu12_ang
        assert _close(_p.slope_eh_per_amu12_ang, _slope, 1e-12 * _kappa_odd, _level)
        assert _close(_p.coupling_eh, _slope * _qz_k, 1e-12 * _kappa_odd, _level)
        assert _close(_p.huang_rhys, (_slope * _qz_k / _hw) ** 2, 1e-8 + 2e-12 * _kappa_odd, _level)
        assert _close(_p.noise_ratio, np.abs(_odd) / _tol, 1e-12 * _kappa_odd)
        _plain = [mk is None for mk in _marks]
        assert all(x is None for x, ok in zip(_p.even_share, _plain) if not ok)   # blank beside any mark
        assert _close(_p.even_share, np.abs(_even) / np.abs(_odd), 1e-12 * (_kappa_odd + _kappa_even), _plain)
        # the harmonicity: (sum_j w_j E_j - E_0) / (omega^2 sigma^2 / 2), omega^2 / 2 = hbar omega / 4 Q_zp^2
        assert math.isclose(_p.harmonicity, (_wt @ _scf - _scf[0]) / (_hw * (_wt @ _q ** 2) / (4 * _qz_k ** 2)), rel_tol=1e-8)
        # the largest atom move at the outer nodes: the outermost move's one formula, |Q_+| max_A |L_A|
        assert one_epsilon(_p.largest_move_ang,
                           abs(_q[1]) * np.linalg.norm(_m.eigenvector_canonical_over_atoms_per_amu12, axis=1).max())
        # Another temperature: at the record's own the record's weights back; at 77 and 600 K the closed form
        assert one_epsilon(_p.at(temperature_k=T).weights, _wt)
        for _t_new in (77.0, 600.0):
            _s_new = q_zp_codata(_m.frequency_cm1) * math.sqrt(2 * nbar_codata(_m.frequency_cm1, _t_new) + 1)
            _r2 = _s_new ** 2 / (_q[1] ** 2 / 3)
            assert np.allclose(_p.at(temperature_k=_t_new).weights, [1 - _r2 / 3, _r2 / 6, _r2 / 6], rtol=1e-8, atol=0)
            _beyond = _m.bind(states.thermal(temperature_k=_t_new)).weights_at(_q).beyond
            assert math.isclose(_beyond, math.erfc(_q[1] / (_s_new * math.sqrt(2))), rel_tol=1e-8)

    h = v.mode(k_s).probe.homo_index_in_window
    meV = 1000.0 * E_h / constants.e
    for _m in (stretch, torsion):
        _p = _m.probe
        print(f"mode {_m.index_1based} ({_m.frequency_cm1:.1f} cm⁻¹): nodes {np.round(_p.q_amu12_ang, 4)} amu½·Å, weights "
              f"{np.round(_p.weights, 4)}")
        _slope_h = _p.slope_eh_per_amu12_ang[h]
        print(f"  HOMO shift {_p.shift_eh[h] * meV:+.1f} meV, LUMO {_p.shift_eh[h + 1] * meV:+.1f} meV, gap "
              f"{_p.gap_shift_eh * meV:+.1f} meV; HOMO slope {_slope_h:+.5f} Eh per amu½·Å, coupling "
              f"{_p.coupling_eh[h] * meV:+.1f} meV, Huang-Rhys {_p.huang_rhys[h]:.3g}; harmonicity {_p.harmonicity:.3f}")
        print("  marks:", _p.marks)
        for _line in _p.said:
            print("  said:", _line)
        print("  at 600 K:", _p.at(temperature_k=600.0).reweighted[0])
    # This methanol's: the torsion is antisymmetric under the mirror, so every level's two sides agree to the noise
    assert parity[k_t] < 0 and set(torsion.probe.marks) == {"noise"}
    # ... its outer nodes stretch O-H past its width (A5), said at the nodes too
    assert torsion.probe.bond_stretches.beyond and not stretch.probe.bond_stretches.beyond
    return h, meV


@app.cell
def _(h, meV, np, plt, stretch, torsion, warm):
    # Cell tags: plot
    # A8. Follow orbital energies along a mode
    _fig, _axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
    for _ax, _m in zip(_axes, (stretch, torsion)):
        _p = _m.probe
        _q, _E = np.asarray(_p.q_amu12_ang), np.asarray(_p.mo_energies_eh)
        _xs = np.linspace(-1.6 * _q[1], 1.6 * _q[1], 200)
        for _i, _name, _colour in ((h, "HOMO", "C0"), (h + 1, "LUMO", "C1")):
            _y = (_E[:, _i] - _E[0, _i]) * meV
            _fit = np.polyfit(_q, _y, 2)                             # the parabola through the three nodes
            _ax.plot(_xs, np.polyval(_fit, _xs), color=_colour, lw=1)
            _ax.plot(_q, _y, "o", color=_colour, label=f"{_name}, its shift {_p.shift_eh[_i] * meV:+.1f} meV")
        _bx = _ax.twinx()
        _density = _m.bind(warm).distribution.pdf(_xs)
        _bx.fill_between(_xs, _density, color="0.85", zorder=0)
        _bx.vlines(_q, 0, np.asarray(_p.weights) * _density.max() / max(_p.weights), colors="0.4", lw=3)
        _bx.set_yticks([])
        _bx.set_ylabel("")
        _ax.set_zorder(_bx.get_zorder() + 1)
        _ax.patch.set_visible(False)
        _ax.set_xlabel(r"$Q$ (amu½·Å)")
        _ax.set_ylabel(r"$\varepsilon - \varepsilon_0$ (meV)")
        _ax.set_title(f"mode {_m.index_1based}, {_m.frequency_cm1:.0f} cm$^{{-1}}$: the levels at the nodes; "
                      f"harmonicity {_p.harmonicity:.2f}", fontsize=9)
        _ax.legend(fontsize=7)
    _fig.suptitle("Orbital-energy shifts at thermal nodes (left axis)\n"
                  "Gray: 300 K coordinate density; bars: node weights, scaled for display", fontsize=10)
    _fig.tight_layout(rect=(0, 0, 1, 0.88))
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A9. Change an isotope and predict the new modes

    Isotope substitution changes the inertia of the nuclei. Within the same electronic potential, the force constants stay fixed. Modes can shift in frequency and mix with nearby modes, so frequency order alone can misidentify a vibration.

    In the following cells, diagonalize the same curvature matrix with new masses and compare both frequencies and displacement patterns.

    [Detailed equations, settings and checks](#b5705f8e)
    """)


@app.cell
def _(E_h, amu, c_cm, constants, math, np, rigid_motions, v, w):
    # A9. Change an isotope and predict the new modes
    _bohr = constants.physical_constants["Bohr radius"][0]
    wavenumber = math.sqrt(E_h / (_bohr ** 2 * amu)) / (2 * math.pi * c_cm)  # cm⁻¹ per √(Eₕ/(bohr² amu)), CODATA's
    D, O18, C13 = 2.01410177812, 17.99915961286, 13.00335483507             # amu, NIST


    def harmonic_modes(x, masses):
        # the stored force constants at the masses given, diagonalised here: the block's symmetric part
        # (an engine's block is symmetric to its own precision), mass-weighted, the whole-body motions of
        # A1's rank rule removed in the new masses' metric, sign(lambda) sqrt(|lambda|) in cm⁻¹
        free = list(x.free_atom_idxs)
        held = sorted(set(range(len(x.element_symbols))) - set(free))
        H = np.asarray(x.hessian_eh_per_bohr2, dtype=float).reshape(3 * len(free), 3 * len(free))
        H = 0.5 * (H + H.T)
        root = np.sqrt(np.repeat(np.asarray(masses, dtype=float)[free], 3))
        Dmw = H / np.outer(root, root)
        rigid = root[:, None] * rigid_motions(x.positions_ang, held)       # a motion u is sqrt(m) u, mass-weighted
        basis = np.linalg.svd(rigid, full_matrices=True)[0][:, rigid.shape[1]:] if rigid.size else np.eye(len(root))
        lam = np.linalg.eigvalsh(basis.T @ Dmw @ basis)
        return np.sign(lam) * np.sqrt(np.abs(lam)) * wavenumber, lam


    def same_modes(got_cm1, want_cm1):
        # the reader's rule of two frequencies (engines/vibration.md § 6.6): every eigenvalue within 1e-6 of the largest
        a, b = (np.sign(np.asarray(f)) * (np.asarray(f) / wavenumber) ** 2 for f in (got_cm1, want_cm1))
        return np.abs(a - b).max() <= 1e-6 * np.abs(b).max()


    # (1) THE RECORD'S OWN MASSES: the stored block gives the stored modes, on both runs
    for _x in (v, w):
        assert same_modes(harmonic_modes(_x, _x.masses_amu)[0], [m.frequency_cm1 for m in _x.modes])
    H = np.asarray(v.hessian_eh_per_bohr2).reshape(18, 18)
    print(f"the methanol's block: {H.shape}, symmetric to {np.abs(H - H.T).max():.1e} of its largest "
          f"{np.abs(H).max():.3f} Eₕ/bohr², on the axes {v.engine_axis_kinds}; CODATA's wavenumber constant {wavenumber:.6f}")
    return C13, D, H, O18, harmonic_modes, same_modes, wavenumber


@app.cell
def _(
    D,
    O,
    harmonic_modes,
    hydroxyl,
    k_s,
    mass,
    math,
    methyl,
    np,
    oh_bond,
    one_epsilon,
    same_modes,
    v,
):
    # Replace hydrogen masses and compare the O–H and O–D stretches.
    # CH3OD AND CD3OD: the hydroxyl H, then every H, made deuterium
    od = v.with_masses({hydroxyl: D})
    cd = od.with_masses({i: D for i in methyl})                             # compounds: every H now D
    for _x, _given in ((od, {hydroxyl: D}), (cd, {i: D for i in [hydroxyl] + methyl})):
        assert _x.masses_given_amu == _given
        assert same_modes([m.frequency_cm1 for m in _x.modes], harmonic_modes(v, _x.masses_amu)[0])
        assert all(m.probe is None for m in _x.modes)                       # a free atom's mass changed: no probe
    assert np.array_equal(od.result_masses_amu, v.masses_amu)            # the result's own masses, kept beside
    print("CH3OD:", od.mass_source)
    _same = v.with_masses({hydroxyl: v.masses_amu[hydroxyl]})               # its own mass again: nothing changes
    assert _same.masses_given_amu == {} and _same.modes == v.modes and _same.mode(k_s).probe is not None

    # The o-d stretch against the two-body estimate sqrt(mu_OH / mu_OD) -- the O-H stretch is a two-body motion:
    _oh_stretch = max(v.modes, key=lambda m: abs(m.bond_change_per_q_per_amu12[oh_bond]))
    od_stretch = max(od.modes, key=lambda m: abs(m.bond_change_per_q_per_amu12[oh_bond]))
    _pair = _oh_stretch.motion_share[O] + _oh_stretch.motion_share[hydroxyl]
    _mu_ = lambda a, b: a * b / (a + b)
    _two_body = _oh_stretch.frequency_cm1 * math.sqrt(_mu_(mass[O], mass[hydroxyl]) / _mu_(mass[O], D))
    # exact where only O and H move; here the rest of the molecule takes 1 - (p_O + p_H) of the stretch's
    # motion (3e-4), and the estimate is held within that share (measured 1e-5)
    assert abs(od_stretch.frequency_cm1 / _two_body - 1) < 1 - _pair
    print(f"O-H stretch: mode {_oh_stretch.index_1based}, {_oh_stretch.frequency_cm1:.2f} cm⁻¹ -> O-D stretch: mode "
          f"{od_stretch.index_1based}, {od_stretch.frequency_cm1:.2f} cm⁻¹; two-body estimate {_two_body:.2f} (the stretch "
          f"{1 - _pair:.1e} off O and H); ratio "
          f"{od_stretch.frequency_cm1 / _oh_stretch.frequency_cm1:.4f} (measured in the gas, 2718/3681 = {2718 / 3681:.3f})")
    # A frequency scale compounds with other masses, in either order: CH3OD's modes at 0.96 of their frequencies,
    # each unscaled frequency kept beside it
    _scaled_od = v.with_frequency_scale(0.96).with_masses({hydroxyl: D})
    assert _scaled_od.frequency_scale == 0.96 and _scaled_od.masses_given_amu == {hydroxyl: D}
    assert one_epsilon([m.frequency_cm1 for m in _scaled_od.modes], [0.96 * m.frequency_cm1 for m in od.modes])
    assert one_epsilon([m.frequency_cm1 for m in _scaled_od.modes], [m.frequency_cm1 for m in od.with_frequency_scale(0.96).modes])
    assert one_epsilon([m.result_frequency_cm1 for m in _scaled_od.modes], [m.frequency_cm1 for m in od.modes])
    _k_od = od_stretch.index_1based
    print(f"  at a frequency scale of 0.96: the O-D stretch at {_scaled_od.mode(_k_od).frequency_cm1:.2f} cm⁻¹, "
          f"unscaled {_scaled_od.mode(_k_od).result_frequency_cm1:.2f}")
    # The c-h stretches, in which the hydroxyl H takes no part: within 0.5 cm⁻¹ (measured 0.3 at most -- they
    # mix anew with their neighbours at the new masses, science/normal-modes.md § 3.2a's figure)
    _ch = [m for m in v.modes if m.frequency_cm1 > 2800 and m.motion_share[hydroxyl] < 1e-3]
    _ch_od = sorted(od.modes, key=lambda m: m.frequency_cm1)[-len(_ch):]
    assert len(_ch) == 3 and all(abs(a.frequency_cm1 - b.frequency_cm1) < 0.5 for a, b in zip(_ch, _ch_od))
    return cd, od, od_stretch


@app.cell
def _(H, cd, mass, math, np, od, r0, rigid_motions, torsion, v, wavenumber):
    # Compare frequency products using the moments of inertia.
    def _principal_moments(masses):
        R = np.asarray(v.positions_ang)
        centre = (masses[:, None] * R).sum(axis=0) / masses.sum()
        I = sum(mi * (ri @ ri * np.eye(3) - np.outer(ri, ri)) for mi, ri in zip(masses, R - centre))
        return np.linalg.eigvalsh(I)


    # The teller-redlich product rule, within 1e-3: the block's whole-body leak (printed) moves each mode by
    # about that leak over its eigenvalue
    for _x in (od, cd):
        _m_new = np.asarray(_x.masses_amu)
        _closed = np.prod(mass / _m_new) ** 1.5 * (_m_new.sum() / mass.sum()) ** 1.5 \
            * math.sqrt(np.prod(_principal_moments(_m_new)) / np.prod(_principal_moments(mass)))
        _got = np.prod([a.frequency_cm1 / b.frequency_cm1 for a, b in zip(_x.modes, v.modes)])
        assert abs(_got / _closed - 1) < 1e-3
        print(f"product rule, {_x.mass_source}: closed form {_closed:.6f}, the modes {_got:.6f} ({_got / _closed - 1:+.1e})")
    _root = np.sqrt(np.repeat(mass, 3))
    _rigid = np.linalg.qr(_root[:, None] * rigid_motions(r0, []))[0]
    _leak = np.linalg.norm((0.5 * (H + H.T) / np.outer(_root, _root)) @ _rigid, axis=0)
    _lam_min = (torsion.frequency_cm1 / wavenumber) ** 2
    print(f"  the block's whole-body leak |D g| up to {_leak.max():.1e}, against the softest mode's eigenvalue "
          f"{_lam_min:.1e}: {_leak.max() / _lam_min:.0e}")


@app.cell
def _(
    C,
    C13,
    O18,
    bond_rate,
    cd,
    math,
    np,
    od,
    one_epsilon,
    refused,
    stated_by_the_rule,
    stretch,
    v,
    w,
):
    # Check the constrained molecule and align isotope modes.
    # THE CO2, ITS CARBON HELD: both oxygens 18-O divide every frequency by sqrt(s) ...
    _heavy = w.with_masses({0: O18, 1: O18})
    assert one_epsilon([a.frequency_cm1 / b.frequency_cm1 for a, b in zip(_heavy.modes, w.modes)],
                       [math.sqrt(w.masses_amu[0] / O18)] * len(w.modes))
    # ... and 13-C on the held carbon changes no mode
    _c13 = w.with_masses({2: C13})
    assert [m.frequency_cm1 for m in _c13.modes] == [m.frequency_cm1 for m in w.modes]
    print(f"CO2, both O 18-O: every mode x {math.sqrt(w.masses_amu[0] / O18):.6f}; {_c13.mass_source}: "
          f"{[round(m.frequency_cm1, 3) for m in _c13.modes]} cm⁻¹, unchanged")
    print("refused:", refused(lambda: v.with_masses({0: "D"})))       # a mass is a number, in amu

    # A mode's direction at other masses (engines/vibration.md § 4.5, engines/vibration-record.md § 6): every mode by the rule ...
    assert all(stated_by_the_rule(x) for x in (w, _heavy, od, cd))
    # ... and with 13-C on the methanol's carbon the C-O stretch stated the other way: matched by its overlap,
    # each mode a unit vector in its own masses' metric (sqrt(m) L), and turned by its sign before it is compared
    methanol_13c = v.with_masses({C: C13})
    assert stated_by_the_rule(methanol_13c)


    def _unit_mass_weighted(x, m):
        u = np.sqrt(np.asarray(x.masses_amu)[list(x.free_atom_idxs)])[:, None] \
            * np.asarray(m.eigenvector_canonical_per_amu12)
        return (u / np.linalg.norm(u)).ravel()


    _overlaps = [float(_unit_mass_weighted(v, stretch) @ _unit_mass_weighted(methanol_13c, m))
                 for m in methanol_13c.modes]
    match = methanol_13c.modes[int(np.argmax(np.abs(_overlaps)))]
    overlap = _overlaps[match.index_1based - 1]
    assert overlap < -0.9                                     # the same motion, stated the other way
    assert np.sign(overlap) * bond_rate(match) * bond_rate(stretch) > 0   # turned, its C-O change the result's sign
    print(f"13C methanol: the C-O stretch is its mode {match.index_1based}, overlap {overlap:+.2f} with the result's -- "
          f"dR_CO/dQ {bond_rate(match):+.4f} as stated, {np.sign(overlap) * bond_rate(match):+.4f} turned, "
          f"against the result's {bond_rate(stretch):+.4f} Å per amu½·Å")
    return match, methanol_13c, overlap


@app.cell
def _(cd, hydroxyl, od, plt, v):
    # Cell tags: plot
    # A9. Change an isotope and predict the new modes
    _fig, _ax = plt.subplots(figsize=(7.6, 4.2))
    for _col, (_name, _x) in enumerate((("CH$_3$OH", v), ("CH$_3$OD", od), ("CD$_3$OD", cd))):
        for _m in _x.modes:
            _mark = "C3" if _m.motion_share[hydroxyl] > 0.3 else "C0"
            _ax.hlines(_m.frequency_cm1, _col - 0.3, _col + 0.3, colors=_mark, lw=2)
    _ax.set_xticks([0, 1, 2], ["CH$_3$OH", "CH$_3$OD", "CD$_3$OD"])
    _ax.set_ylabel(r"frequency (cm$^{-1}$)")
    _ax.set_title("the modes at other masses, from one run's force constants\n"
                  "(red: modes moving the hydroxyl H or D for more than 0.3 of their motion)", fontsize=10)
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Supplement S2 — Constrained CO₂ and SIESTA-specific results

    CO₂ has its carbon held in the supplied calculation. Its partial Hessian, free-atom charge response, and engine-specific optical outputs extend the fully free methanol workflow; they are not the reference explanation of normal-mode sampling.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A10. Estimate infrared strengths from atomic charges

    For the constrained CO₂ example, track how charges assigned to the free oxygens change as they move. Different ways of assigning the same electronic charge can give different intensities.

    In the following cells, reconstruct the dipole derivatives from displaced structures and compare the directional responses under both charge assignments.

    [Detailed equations, settings and checks](#1e81fd17)
    """)


@app.cell
def _(Path, atom_index_map, co2_folder, openable, run_folder, v, w, xr):
    # A10. Estimate infrared strengths from atomic charges
    co2_modes = {m.index_1based: m for m in w.modes}
    oxy = list(w.free_atom_idxs)                                     # the free atoms, the oxygens
    held_co2 = sorted(set(range(len(w.element_symbols))) - set(oxy))
    co2_data = Path(openable(co2_folder)[0]).with_suffix(".nc")      # the CO2's data file, CO2.spectra.nc

    # Your atom order and siesta's: the rows by your index; SIESTA ran a copy with the held atoms first ...
    _amap = atom_index_map(co2_data)
    assert _amap.listed_by == "user_index" and _amap.user == tuple(range(len(w.element_symbols)))
    assert sorted(_amap.engine[i] for i in held_co2) == list(range(len(held_co2)))
    # ... and PySCF ran the methanol in your order
    assert atom_index_map(Path(openable(run_folder)[0]).with_suffix(".nc")).engine == tuple(range(len(v.element_symbols)))
    print("the CO2's atoms, yours -> SIESTA's:", ", ".join(f"{w.element_symbols[u]}{u} -> {e}" for u, e in zip(_amap.user, _amap.engine)))

    # The charges as labelled arrays: the reference, then each free atom's six pushes (-x, +x, -y, +y, -z, +z)
    pc = xr.load_dataset(co2_data, group="partial_charges")
    assert pc.attrs["atoms_listed_by"] == "user_index" and list(pc.engine_atom_index.values) == list(_amap.engine)
    assert pc.sizes["fc_step"] == 1 + 6 * len(oxy)
    delta_fc = float(pc.fc_displacement_ang)                         # the force-constant run's push, Å
    return co2_data, co2_modes, delta_fc, held_co2, oxy, pc


@app.cell
def _(
    channel_rule,
    co2_folder,
    delta_fc,
    e_ang_in_debye,
    held_co2,
    infrared_view,
    np,
    one_epsilon,
    oxy,
    pc,
    projected_on_mode,
    w,
):
    # Rebuild the dipole derivative from displaced atomic charges.
    def _from_the_charges(partition):
        # the free atoms' dipole about their centre of mass at the relaxed geometry, and their charge, at each
        # push -- the relaxed geometry, the pushed atom moved by its side times the push -- then each free atom's
        # derivative along x, y and z by the central difference of its two sides
        q = pc[f"{partition}_charge_e"].values
        r_eq, m_free = np.asarray(w.positions_ang, dtype=float), np.asarray(w.masses_amu)[oxy]
        centre = (m_free[:, None] * r_eq[oxy]).sum(axis=0) / m_free.sum()
        dipole, charge = [], []
        for i in range(pc.sizes["fc_step"]):
            r = r_eq.copy()
            if i:                                                    # step 0 is the reference
                r[int(pc.displaced_atom[i]), "xyz".index(pc.displaced_axis[i].item())] += int(pc.displaced_side[i]) * delta_fc
            dipole.append(((r[oxy] - centre) * q[i, oxy][:, None]).sum(axis=0))
            charge.append(q[i, oxy].sum())
        d_mu, d_q = np.zeros((len(oxy), 3, 3)), np.zeros((len(oxy), 3))
        for i in range(1, pc.sizes["fc_step"], 2):                   # one atom's two sides along one axis
            assert (int(pc.displaced_side[i]), int(pc.displaced_side[i + 1])) == (-1, 1)
            k, b = oxy.index(int(pc.displaced_atom[i])), "xyz".index(pc.displaced_axis[i].item())
            d_mu[k, b] = (dipole[i + 1] - dipole[i]) / (2 * delta_fc)
            d_q[k, b] = (charge[i + 1] - charge[i]) / (2 * delta_fc)
        return d_mu, d_q


    # The view's dmu/dQ AND dq/dQ, REBUILT FROM THE CHARGES: projected onto each mode's free rows, within one
    # epsilon, for both partitions -- the pattern's two shapes the same rows
    for _partition in ("hirshfeld", "voronoi"):
        _d_mu, _d_q = _from_the_charges(_partition)
        _seen = infrared_view(co2_folder, partition=_partition)
        _mine_mu, _mine_q = [], []
        for _m in w.modes:
            _L_free, _L_all = np.asarray(_m.eigenvector_canonical_per_amu12), _m.eigenvector_canonical_over_atoms_per_amu12
            assert _L_free.shape == (len(oxy), 3) and _L_all.shape == (len(w.element_symbols), 3)
            assert np.array_equal(_L_all[oxy], _L_free) and not _L_all[held_co2].any()
            _mine_mu.append(projected_on_mode(_d_mu, _L_free))
            _mine_q.append(float(projected_on_mode(_d_q, _L_free)))
        assert one_epsilon([x.dmu_dq_e_per_amu12 for x in _seen.modes], _mine_mu)
        assert one_epsilon([x.charge_moved_e_per_amu12_ang for x in _seen.modes], _mine_q)
    print(f"the charges at the reference (Hirshfeld, e): {np.round(pc.hirshfeld_charge_e.sel(fc_step=0).values, 4)}; "
          f"{pc.sizes['fc_step']} pushes of {delta_fc:.5f} Å")

    iz = infrared_view(co2_folder)                                   # z and Hirshfeld, the defaults
    assert iz.orientation == "held" and iz.source == "charges" and iz.partition == "hirshfeld" and iz.direction_name == "z"
    assert iz.atoms == w.free_atom_idxs
    views = {name: infrared_view(co2_folder, direction=name) for name in ("x", "y", "z")}
    views["z, Voronoi"] = infrared_view(co2_folder, direction="z", partition="voronoi")
    for _name, _view in views.items():
        _e = {"x": [1, 0, 0], "y": [0, 1, 0]}.get(_name[0], [0, 0, 1])
        _vec = np.array([x.dmu_dq_e_per_amu12 for x in _view.modes]) * e_ang_in_debye   # D/(Å·amu½)
        _want = 3 * 42.2561 * (_vec @ np.asarray(_e, dtype=float)) ** 2
        assert np.allclose([x.intensity_km_mol for x in _view.modes], _want, rtol=1e-8, atol=1e-8 * _want.max())
        _mine = channel_rule([x.intensity_km_mol for x in _view.modes], [True] * len(_view.modes), 1e-3, 1e-4)
        assert [x.ir_active for x in _view.modes] == _mine["active"] and _view.band["found"] == _mine["found"]
        print(f"{_name:>10}: " + ", ".join(f"mode {x.index_1based} {x.intensity_km_mol:.3g}{' active' if x.ir_active else ''}"
                                           for x in _view.modes))
    return iz, views


@app.cell
def _(co2_modes, iz, math, oxy, views):
    # Identify the bending and stretching signals by symmetry.
    # The modes by their symmetry, found from their patterns: in the antisymmetric stretch both oxygens' z move
    # the same way (one C-O shortens as the other lengthens); in the symmetric one, opposite ways (both lengthen)
    _z_of = {k: m.eigenvector_canonical_over_atoms_per_amu12[oxy, 2] for k, m in co2_modes.items()}
    _stretches = [k for k in co2_modes if co2_modes[k].frequency_cm1 > 1000]     # this CO2's: the bends lie below
    antisym = max(_stretches, key=lambda k: abs(_z_of[k].sum()))
    sym = max(_stretches, key=lambda k: abs(_z_of[k][0] - _z_of[k][1]))
    bends = [k for k in co2_modes if k not in _stretches]
    assert antisym != sym and len(bends) == 2
    # THIS CO2'S NUMBERING: the bends 1 and 2, the antisymmetric stretch 3, the symmetric 4
    assert (bends, antisym, sym) == ([1, 2], 3, 4)
    # The centre of inversion: along z only the antisymmetric stretch; across it the bends
    assert [x.index_1based for x in views["z"].modes if x.ir_active] == [antisym]
    assert sorted(x.index_1based for x in views["x"].modes if x.ir_active) == bends
    # ... the bend pair's sum the same along any direction across the axis
    assert math.isclose(sum(views["x"].modes[k - 1].intensity_km_mol for k in bends),
                        sum(views["y"].modes[k - 1].intensity_km_mol for k in bends), rel_tol=1e-9)
    # ... and the symmetric stretch absorbing eta^2 of the band, eta the two stretches' mixing
    _zt = _z_of[antisym]
    eta = float((_zt[1] - _zt[0]) / (_zt[0] + _zt[1]))
    _leftover = iz.modes[sym - 1].relative
    assert abs(_leftover / eta ** 2 - 1) < 0.1
    print(f"\nthe bends, modes {bends}; the antisymmetric stretch, mode {antisym}; the symmetric stretch, mode {sym}")
    print(f"the mixing eta = {eta:.5f}, eta^2 = {eta ** 2:.2e}; the symmetric stretch absorbs {_leftover:.2e} of the band along z")
    print("the charge each mode moves into the free oxygens (e per amu½·Å):",
          ", ".join(f"{x.index_1based}: {x.charge_moved_e_per_amu12_ang:.1e}" for x in iz.modes))
    print("the cut:", iz.cut["words"])
    _hirsh, _voro = (views[n].modes[antisym - 1].intensity_km_mol for n in ("z", "z, Voronoi"))
    print(f"the band by Hirshfeld's charges {_hirsh:.1f} km/mol, by Voronoi's {_voro:.1f}: {_voro / _hirsh:.2f} times -- "
          f"a partition is a choice, not a measurement")
    return antisym, bends, eta, sym


@app.cell
def _(antisym, bends, co2_modes, iz, np, plt, views):
    # Cell tags: plot
    # A10. Estimate infrared strengths from atomic charges
    _fig, _ax = plt.subplots(figsize=(8.6, 3.8))
    _view_names = list(views)
    _width = 0.2
    for _j, _name in enumerate(_view_names):
        _values = [max(x.intensity_km_mol, 1e-18) for x in views[_name].modes]
        _ax.bar(np.arange(1, 5) + (_j - 1.5) * _width, _values, width=_width, label=f"light along {_name}")
    _ax.axhline(iz.cut["cut_km_mol"], color="k", ls=":", lw=1, label="the cut along z, a ten-thousandth")
    _ax.set_yscale("log")
    _ax.set_ylim(1e-18, 3e3)
    _ax.set_xticks(range(1, 5), [f"mode {k}\n{co2_modes[k].frequency_cm1:.0f} cm$^{{-1}}$\n"
                                 + ("bend" if k in bends else "antisym. stretch" if k == antisym else "sym. stretch")
                                 for k in range(1, 5)],
                   fontsize=8)
    _ax.set_ylabel("infrared strength (km/mol)")
    _ax.set_title("the CO$_2$ held at its carbon: the infrared from the free atoms' charges", fontsize=10)
    _ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A11. Compare static Raman response with the response at a laser frequency

    The static electric response and the response to a 633 nm laser weight the electronic spectrum differently. Their changes along a vibration can therefore give different Raman strengths.

    In the following cells, inspect paired optical calculations, reconstruct the strengths and compare the modes before examining the frequency integral below.

    [Detailed equations, settings and checks](#520da6ad)
    """)


@app.cell
def _(
    antisym,
    channel_rule,
    co2_folder,
    co2_modes,
    constants,
    eta,
    iz,
    math,
    np,
    one_epsilon,
    raman_view,
    read_optical_data,
    sym,
    w,
):
    # A11. Compare static Raman response with the response at a laser frequency
    co2_raman = raman_view(co2_folder, laser_nm=633)
    # The optical calls, as data -- the relaxed geometry's, then each mode's +dQ and -dQ: each call's push the
    # view's, and its geometry R0 + side dQ L in your atom order within 1e-8 Å (the geometry as the call's own
    # output printed it, rounded near the ninth decimal; measured 4e-9 Å)
    _optical_file = next(n["name"] for n in co2_raman.derived_from if n["name"].endswith(".optical.nc"))
    optical = read_optical_data(co2_folder / _optical_file)
    calls = optical["frames"]
    assert len(calls) == 1 + 2 * len(w.modes) and calls[0]["side"] == 0
    _r_ref = np.asarray(calls[0]["position_ang"])
    assert np.abs(_r_ref - w.positions_ang).max() <= 1e-8
    for _call in calls[1:]:
        _m = co2_modes[_call["mode"]]
        assert math.isclose(_call["dq_amu12_ang"], co2_raman.modes[_call["mode"] - 1].dq_amu12_ang, rel_tol=1e-12)
        _want = _r_ref + _call["side"] * _call["dq_amu12_ang"] * _m.eigenvector_canonical_over_atoms_per_amu12
        assert np.abs(np.asarray(_call["position_ang"]) - _want).max() <= 1e-8
        assert np.asarray(_call["eps2"]).shape[-1] == len(optical["photon_energy_ev"])
    print(f"{_optical_file}: {len(calls)} calls -- the relaxed geometry, then " +
          ", ".join(f"mode {c['mode']} {'+' if c['side'] > 0 else '-'}" for c in calls[1:]) +
          f"; each eps2 on {len(optical['photon_energy_ev'])} photon energies from 0 to {optical['photon_energy_ev'][-1]:.1f} eV")
    # 1. THE PHOTON'S ENERGY, h c / lambda, against CODATA
    assert math.isclose(co2_raman.photon_energy_ev, constants.h * constants.c / 633e-9 / constants.e, rel_tol=1e-8)
    assert co2_raman.broaden_ev == co2_raman.run_broaden_ev and co2_raman.direction_name == "z"
    strength = np.array([x.strength_laser_a4_amu for x in co2_raman.modes])
    # 6. R = |d alpha / dQ|^2, the real part's change squared plus the imaginary part's; static, its own squared
    assert one_epsilon(strength, [x.dalpha_dq_laser_real_a2_per_amu12 ** 2 + x.dalpha_dq_laser_imag_a2_per_amu12 ** 2
                                  for x in co2_raman.modes])
    assert one_epsilon([x.strength_static_a4_amu for x in co2_raman.modes], [x.dalpha_dq_static_a2_per_amu12 ** 2 for x in co2_raman.modes])
    # The verdicts, A6's rule, at a ten-thousandth and a millionth
    for _share in (1e-4, 1e-6):
        _seen = co2_raman if _share == 1e-4 else raman_view(co2_folder, laser_nm=633, activity_share=_share)
        _mine = channel_rule(strength, [True] * len(strength), 1e-3, _share)
        assert [x.raman_active for x in _seen.modes] == _mine["active"]
        assert math.isclose(_seen.cut["cut_a4_amu"], _share * strength.max(), rel_tol=1e-12) and _seen.cut["share"] == _share
        assert _seen.band["found"] == _mine["found"] and math.isclose(_seen.cut["widest_gap_decades"], _mine["decades"], rel_tol=1e-12)
        print(f"share {_share:g}: active {[x.index_1based for x in _seen.modes if x.raman_active]} -- {_seen.cut['words']}")
    # THIS CO2'S: the symmetric stretch the one band; the antisymmetric stretch eta^2 of it; and the two channels
    # exclude each other
    assert [x.index_1based for x in co2_raman.modes if x.raman_active] == [sym]
    assert abs(co2_raman.modes[antisym - 1].relative / eta ** 2 - 1) < 0.1
    assert not any(a.raman_active and b.ir_active for a, b in zip(co2_raman.modes, iz.modes))
    print(f"\n633 nm = {co2_raman.photon_energy_ev:.5f} eV; the run's width {co2_raman.broaden_ev:.4f} eV; the polarizability "
          f"{co2_raman.alpha_static_a3:.3f} Å³ static, {co2_raman.alpha_laser_real_a3:.3f} at the laser")
    for _x in co2_raman.modes:
        print(f"mode {_x.index_1based} ({_x.frequency_cm1:7.2f} cm⁻¹): {_x.strength_laser_a4_amu:.3g} Å⁴/amu at the laser, "
              f"{_x.strength_static_a4_amu:.3g} static, {_x.relative:.2g} of the band, {_x.state}")
    print("read from:", ", ".join(f"{n['name']} ({n['sha256'][:12]}...)" for n in co2_raman.derived_from))
    return calls, co2_raman, optical, strength


@app.cell
def _(antisym, bends, co2_raman, math, np, plt, strength):
    # Cell tags: plot
    # A11. Compare static Raman response with the response at a laser frequency
    _fig, _ax = plt.subplots(figsize=(8.0, 3.9))
    _ks = np.arange(1, len(co2_raman.modes) + 1)
    _ax.bar(_ks - 0.18, strength, width=0.36, label="at 633 nm")
    _ax.bar(_ks + 0.18, [x.strength_static_a4_amu for x in co2_raman.modes], width=0.36, label="static")
    _ax.axhline(co2_raman.cut["cut_a4_amu"], color="k", ls=":", lw=1, label="the cut, a ten-thousandth")
    _ax.axhline(1e-3, color="0.5", ls="--", lw=1, label="the band floor (A6), 1e-3 Å$^4$/amu")
    _hi, _lo = co2_raman.cut["above_gap_a4_amu"], co2_raman.cut["below_gap_a4_amu"]
    _ax.annotate("", xy=(4.6, _lo), xytext=(4.6, _hi), arrowprops=dict(arrowstyle="<->", color="C3"))
    _ax.text(4.65, math.sqrt(_hi * _lo), f"the widest gap,\n{co2_raman.cut['widest_gap_decades']:.1f} decades", color="C3", fontsize=8,
             va="center")
    _ax.set_yscale("log")
    _ax.set_xlim(0.4, 5.6)
    _ax.set_xticks(_ks, [f"mode {k}\n" + ("bend" if k in bends else "antisym. stretch" if k == antisym else "sym. stretch")
                      for k in _ks], fontsize=8)
    _ax.set_ylabel(r"Raman strength (Å$^4$/amu)")
    _ax.set_title("the CO$_2$'s Raman at 633 nm, along z: one band, by the centre of inversion", fontsize=10)
    _ax.legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **The static strength and the strength at the laser — one formula, two weights** (`science/vibrational-optical-response.md` § 3.1, § 3.2a). The two bars of each mode read the same three spectra — the relaxed geometry's and the mode's two pushed ones — so they count the same electrons, the whole cell's, and the same motion, the free atoms pushed $\pm\delta Q$. They differ in one thing: the weight each photon energy $\omega'$ of the spectrum takes in the polarizability's real part,

    $$
    \begin{aligned}
    &\mathrm{Re}\,\alpha_{\hat e\hat e}(\omega) = \frac{V}{4\pi}\,\frac{2}{\pi}\,\mathrm{P}\!\int_0^{E_{\max}} \varepsilon_2(\omega')\,w(\omega')\,d\omega', \\
    &w_{\text{static}}(\omega') = \frac{1}{\omega'}, \\
    &w_{\text{laser}}(\omega') = \frac{\omega'}{\omega'^2 - \omega_L^2},
    \end{aligned}
    $$

    P the principal value. At the laser $\alpha$ also has an imaginary part, $\frac{V}{4\pi}\,\varepsilon_2(\omega_L)$, the absorption there (§ 3.2a, step 4). Both matter only where the spectrum absorbs at the laser's energy; on this CO₂ nothing does, so the plain integral is the whole of $\alpha$. The cell checks that first, then computes both by hand from the stored $\varepsilon_2$ and holds them to the view's: the polarizability in Å³, its change along each mode in Å²/amu½, the strength in Å⁴/amu.

    - **On this CO₂** the first transition lies at about four times the laser's energy. There the laser's weight is the static one times $\omega'^2/(\omega'^2-\omega_L^2)$, a little above one: the polarizability rises 5 %, the symmetric stretch's strength a quarter.
    - **Beside a metal** the smallest gaps are the gold's pairs at the Fermi level, a hundredth of an eV and more apart: SIESTA keeps none closer than 10⁻³ Ry, 0.0136 eV (§ 3.1), and a gold–BDT–gold junction's strongest is at 0.027 eV. They take the static weight's largest values and almost none of the laser's (the cell's last lines). The static number is then a remainder the run's settings make. On that junction, two runs that differ only in their cutoff and their width moved it 3.7-fold, and the strength at 633 nm 6.5 % (`science/vibrational-optical-response.md` § 3.2a, *Measured on a junction*). Read the laser's.
    """)


@app.cell
def _(calls, co2_raman, math, np, optical):
    # A11. Compare static Raman response with the response at a laser frequency
    # One formula, two weights: Re alpha = V/4pi (2/pi) P int eps2(w') w(w') dw' -- static w = 1/w', at the laser
    # w = w'/(w'^2 - wL^2), and Im alpha = V/4pi eps2(wL) -- by hand on the stored spectra, at the run's own width (the
    # view's here), held to the view
    energy_ev = np.asarray(optical["photon_energy_ev"])
    laser_ev, above_zero = co2_raman.photon_energy_ev, energy_ev > 0
    raman_weights = {"static": 1 / energy_ev[above_zero],
                     "at 633 nm": energy_ev[above_zero] / (energy_ev[above_zero] ** 2 - laser_ev ** 2)}


    def eps2_along_z(call):
        return np.asarray(call["eps2"]).sum(axis=0)[above_zero]


    def alpha_by_hand(call, kind_weight):                                  # Å³
        return (co2_raman.cell_volume_a3 / (4 * math.pi) * 2 / math.pi
                * np.trapezoid(eps2_along_z(call) * kind_weight, energy_ev[above_zero]))


    eps2_relaxed = eps2_along_z(calls[0])
    # Nothing absorbs at the laser -- asked first, since only then is the plain integral the whole of alpha: the
    # spectrum is zero up to twice the laser's energy, so the imaginary part is zero and the principal value the plain
    # integral; and each weight the laser gives is the static one times w'^2/(w'^2 - wL^2) -- largest at the lowest
    # w' that absorbs
    _absorbs_from = energy_ev[above_zero][np.argmax(eps2_relaxed > 0)]
    first_transition = energy_ev[above_zero][np.argmax(eps2_relaxed > 1e-3 * eps2_relaxed.max())]   # a thousandth of the peak
    assert _absorbs_from > 2 * laser_ev and co2_raman.alpha_laser_imag_a3 == 0.0 and first_transition > 4 * laser_ev
    alpha_static, alpha_laser = (alpha_by_hand(calls[0], kind_weight) for kind_weight in raman_weights.values())
    assert math.isclose(alpha_static, co2_raman.alpha_static_a3, rel_tol=1e-12)
    assert math.isclose(alpha_laser, co2_raman.alpha_laser_real_a3, rel_tol=1e-12)
    assert 1 < alpha_laser / alpha_static < _absorbs_from ** 2 / (_absorbs_from ** 2 - laser_ev ** 2)
    return (
        above_zero,
        alpha_by_hand,
        alpha_laser,
        alpha_static,
        energy_ev,
        eps2_relaxed,
        first_transition,
        laser_ev,
        raman_weights,
    )


@app.cell
def _(
    above_zero,
    alpha_by_hand,
    alpha_laser,
    alpha_static,
    calls,
    co2_raman,
    energy_ev,
    eps2_relaxed,
    first_transition,
    laser_ev,
    math,
    np,
    plt,
    raman_weights,
    sym,
):
    # Cell tags: plot
    # Differentiate the static and laser responses along the same mode.
    # Each mode's change, both weights on the same two pushed spectra -- Å²/amu½
    for _mode_row in co2_raman.modes:
        _pushed_calls = {c["side"]: c for c in calls if c.get("mode") == _mode_row.index_1based}
        for _kind_weight, _view_value in zip(raman_weights.values(), (_mode_row.dalpha_dq_static_a2_per_amu12,
                                                                     _mode_row.dalpha_dq_laser_real_a2_per_amu12)):
            _hand_value = ((alpha_by_hand(_pushed_calls[1], _kind_weight) - alpha_by_hand(_pushed_calls[-1], _kind_weight))
                           / (2 * _mode_row.dq_amu12_ang))
            assert math.isclose(_hand_value, _view_value, rel_tol=1e-9, abs_tol=1e-12)   # the bends' ~1e-9: rounding
        assert _mode_row.dalpha_dq_laser_imag_a2_per_amu12 == 0.0
    _sym_row = co2_raman.modes[sym - 1]
    print(f"the first transition {first_transition:.2f} eV, {first_transition / laser_ev:.1f} times the laser's "
          f"{laser_ev:.3f} eV")
    print(f"mode {sym}, the symmetric stretch, pushed ±{_sym_row.dq_amu12_ang:.4f} amu½·Å:")
    for _row_label, _alpha_value, _dalpha, _strength_value in (
            ("static", alpha_static, _sym_row.dalpha_dq_static_a2_per_amu12, _sym_row.strength_static_a4_amu),
            ("at 633 nm", alpha_laser, _sym_row.dalpha_dq_laser_real_a2_per_amu12, _sym_row.strength_laser_a4_amu)):
        print(f"  {_row_label:9s}  α {_alpha_value:.3f} Å³   ∂α/∂Q {_dalpha:.3f} Å²/amu½   "
              f"R = |∂α/∂Q|² {_strength_value:.1f} Å⁴/amu")
    print(f"  the laser's over the static: α ×{alpha_laser / alpha_static:.3f}, "
          f"R ×{_sym_row.strength_laser_a4_amu / _sym_row.strength_static_a4_amu:.3f}")
    # What one photon energy weighs: a gold pair at the Fermi level -- 0.027 eV, a gold-BDT-gold junction's strongest
    # line near zero (science § 3.2a; SIESTA keeps none closer than 1e-3 Ry, 0.0136 eV) -- against this CO2's
    _gold_gap = 0.027
    assert abs(_gold_gap / (_gold_gap ** 2 - laser_ev ** 2) * _gold_gap) < 1e-3  # almost none of the static weight
    for _gap_ev, _pair_where in ((_gold_gap, "a gold pair at the Fermi level"), (first_transition, "this CO₂'s first transition")):
        print(f"  {_pair_where}, {_gap_ev:.3g} eV: weight {1 / _gap_ev:.3g} /eV static, "
              f"{_gap_ev / (_gap_ev ** 2 - laser_ev ** 2):.3g} /eV at 633 nm")

    _fig, (_ax_eps2, _ax_alpha) = plt.subplots(2, 1, figsize=(8.0, 5.2), sharex=True)
    _ax_eps2.plot(energy_ev[above_zero], eps2_relaxed, lw=1, color="0.3")
    _ax_eps2.axvline(laser_ev, color="C3", ls=":", lw=1)
    _ax_eps2.text(laser_ev + 0.3, 0.8 * eps2_relaxed.max(), "the laser, 633 nm", color="C3", fontsize=8)
    _ax_eps2.set_ylabel(r"$\varepsilon_2$ along z")
    _ax_eps2.set_title("where the CO$_2$'s polarizability comes from: the same spectrum, two weights", fontsize=10)
    for (_row_label, _kind_weight), _line_colour in zip(raman_weights.items(), ("C0", "C1")):
        _integrand = eps2_relaxed * _kind_weight
        _running_alpha = co2_raman.cell_volume_a3 / (4 * math.pi) * 2 / math.pi * np.concatenate(
            ([0.0], np.cumsum(0.5 * (_integrand[1:] + _integrand[:-1]) * np.diff(energy_ev[above_zero]))))
        _ax_alpha.plot(energy_ev[above_zero], _running_alpha, lw=1.5, color=_line_colour,
                       label=f"{_row_label}: {_running_alpha[-1]:.3f} Å³")
    _ax_alpha.set_xlabel("photon energy (eV)")
    _ax_alpha.set_ylabel(r"$\alpha$ up to this energy (Å$^3$)")
    _ax_alpha.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What the cutoff leaves out** (`science/vibrational-optical-response.md` § 3.1a, § 3.1d; `engines/vibration-raman.md` § 3). A molecule absorbs nothing below its HOMO–LUMO gap — the energy between its highest filled state and its lowest empty one — so its spectrum, and every pair of states the Raman strength sums, starts there. Each optical call records its gap, read from the call's own `.EIG`. Cut the run's spectra lower — at 0.45, 0.50 and 0.55 of its cutoff, each cut above the gap and twice the laser's energy — and each active mode's strength moves by what the pairs near the top add. On this CO₂ the symmetric stretch loses a third, the same at all three cuts: nothing between 9 and 11 eV, all from the pairs between 11 and 20 eV. The move says where the strength comes from; it is never a bound on the run's error — against the same run computed to 3 Ry (40.8 eV), § 3.1a measures its ∂α/∂Q at 20 eV 0.35 % off.
    """)


@app.cell
def _(
    calls,
    co2_folder,
    co2_raman,
    energy_ev,
    first_transition,
    laser_ev,
    math,
    raman_stages,
    raman_view,
):
    # A11. What the cutoff leaves out: the same view on the spectra cut lower
    # THE GAP, as each call's record step read it from the call's own .EIG -- the relaxed geometry's lowest channel:
    # below it nothing absorbs, so the spectrum's first transition sits at it, within three widths
    _gap_ev = min(g for g in calls[0]["homo_lumo_gap_ev"] if g is not None)
    assert 0 <= _gap_ev - first_transition < 3 * co2_raman.broaden_ev
    # THE THREE CUTS, by hand: the view on the spectra cut at 0.45, 0.50 and 0.55 of the run's cutoff, each active
    # mode's largest relative move -- said only where every cut lies above the gap and twice the laser's energy
    _table = raman_stages(co2_folder, laser_nm=633)         # the door a script reads: here one stage, this run
    (_stage,) = _table.stages
    _cutoff_ev = _stage.cutoff_ev
    assert abs(energy_ev[-1] - _cutoff_ev) < 0.01           # the spectra end at the run's cutoff, Optical.Energy.Maximum
    _cuts_ev = [share * _cutoff_ev for share in (0.45, 0.50, 0.55)]
    assert min(_cuts_ev) > max(_gap_ev, 2 * laser_ev)
    _cut_views = [raman_view(co2_folder, laser_nm=633, cut_ev=c) for c in _cuts_ev]
    _moves = {row.index_1based: max(((v.modes[k].strength_laser_a4_amu - row.strength_laser_a4_amu)
                                     / row.strength_laser_a4_amu for v in _cut_views), key=abs)
              for k, row in enumerate(co2_raman.modes) if row.raman_active}
    # ...HELD TO THE DOOR'S: its gap, its cuts and a move for each active mode alone
    assert math.isclose(_stage.cuts.gap_ev, _gap_ev, rel_tol=1e-12)
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(_stage.cuts.cuts_ev, _cuts_ev))
    assert {k for k, v in _stage.cuts.moves.items() if v is not None} == set(_moves)
    assert all(math.isclose(_stage.cuts.moves[k], v, rel_tol=1e-12) for k, v in _moves.items())
    print(f"the HOMO-LUMO gap {_gap_ev:.2f} eV at the relaxed geometry; the spectrum's first transition "
          f"{first_transition:.2f} eV")
    for _k, _move in _moves.items():
        _at_cuts = ", ".join(f"{v.modes[_k - 1].strength_laser_a4_amu:.2f}" for v in _cut_views)
        print(f"mode {_k}: {co2_raman.modes[_k - 1].strength_laser_a4_amu:.2f} Å⁴/amu to {_cutoff_ev:g} eV; "
              f"cut at {_stage.cuts.to_wire()['cuts_words']}: {_at_cuts} -- the largest move {100 * _move:+.1f} %")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A12. Choose the displacement for a numerical derivative

    A derivative can be estimated from calculations on either side of equilibrium. A fixed atomic displacement and a fixed fraction of the oscillator width generally give different coordinate steps.

    In the following cells, compute both steps for each mode and compare them in units of that mode’s ground-state width.

    [Detailed equations, settings and checks](#f1c58652)
    """)


@app.cell
def _(
    RAMAN_STEPS,
    co2_modes,
    co2_raman,
    k_s,
    k_t,
    largest_move,
    math,
    q_zp_codata,
    raman_step_q,
    raman_step_words,
    sym,
    v,
    w,
):
    # A12. Choose the displacement for a numerical derivative
    delta = co2_raman.delta_ang                                      # the CO2 run's force-constant step, Å
    assert RAMAN_STEPS == ("force_constant_step", "zero_point_fraction")
    assert co2_raman.step == {"rule": "zero_point_fraction", "zero_point_fraction": 0.5}   # the default
    assert co2_raman.step_words == raman_step_words("zero_point_fraction", zero_point_fraction=0.5)
    pushes = {}
    for _name, _x in (("methanol", v), ("CO2", w)):
        for _m in _x.modes:
            _L = _m.eigenvector_canonical_over_atoms_per_amu12
            _fc, _rule_fc = raman_step_q("force_constant_step", _L, delta_ang=delta, frequency_cm1=_m.frequency_cm1,
                                         has_imag=_m.has_imag)
            _zp, _rule_zp = raman_step_q("zero_point_fraction", _L, delta_ang=delta, frequency_cm1=_m.frequency_cm1,
                                         has_imag=_m.has_imag, zero_point_fraction=0.5)
            assert (_rule_fc, _rule_zp) == ("force_constant_step", "zero_point_fraction")
            assert math.isclose(_fc, delta / largest_move(_L), rel_tol=1e-12)
            assert math.isclose(_zp, 0.5 * q_zp_codata(_m.frequency_cm1), rel_tol=1e-8)
            # in units of the mode's zero-point amplitude: delta / u_zp, its largest zero-point move
            assert math.isclose(_fc / _m.zero_point_amplitude_amu12_ang, delta / _m.largest_zero_point_move_ang, rel_tol=1e-12)
            pushes[(_name, _m.index_1based)] = (_m.frequency_cm1, _fc / _m.zero_point_amplitude_amu12_ang)
    # The view's own pushes are its run's rule's -- half of each mode's zero-point amplitude -- each stating
    # its most-moving atom's move
    for _x in co2_raman.modes:
        _L = co2_modes[_x.index_1based].eigenvector_canonical_over_atoms_per_amu12
        assert math.isclose(_x.dq_amu12_ang, raman_step_q(co2_raman.step["rule"], _L, delta_ang=delta,
                                                          frequency_cm1=_x.frequency_cm1, has_imag=False,
                                                          zero_point_fraction=co2_raman.step["zero_point_fraction"])[0],
                            rel_tol=1e-12)
        assert math.isclose(_x.largest_move_ang, _x.dq_amu12_ang * largest_move(_L), rel_tol=1e-12)
    # An imaginary mode under the zero-point rule falls back to the force-constant step, and the words name it
    assert raman_step_q("zero_point_fraction", _L, delta_ang=delta, frequency_cm1=-150.0, has_imag=True,
                        zero_point_fraction=0.5)[1] == "force_constant_step"
    # A made-up case -- neither run has an imaginary mode (A1): the words, were mode 1 one
    print("were mode 1 imaginary:", raman_step_words("zero_point_fraction", zero_point_fraction=0.5, imaginary_modes=[1]))
    print("the run's step:", co2_raman.step_words)
    for (_name, _k), (_nu, _ratio) in pushes.items():
        if (_name, _k) in (("methanol", k_t), ("methanol", k_s), ("methanol", 12), ("CO2", 1), ("CO2", sym)):
            print(f"  {_name} mode {_k} ({_nu:.0f} cm⁻¹): the force-constant step pushes it {_ratio:.3f} of its zero-point "
                  f"amplitude; half the zero-point amplitude, 0.5")
    return delta, pushes


@app.cell
def _(delta, k_s, k_t, plt, pushes, stretch, v):
    # Cell tags: plot
    # A12. Choose the displacement for a numerical derivative
    _fig, _ax = plt.subplots(figsize=(7.6, 3.8))
    for _name, _marker in (("methanol", "o"), ("CO2", "s")):
        _nu = [f for (n, k), (f, r) in pushes.items() if n == _name]
        _ratio = [r for (n, k), (f, r) in pushes.items() if n == _name]
        _ax.plot(_nu, _ratio, _marker, label=f"{_name}: the force-constant step, {delta:.5f} Å")
    _ax.axhline(0.5, color="C3", lw=1.5, label="half the zero-point amplitude, every mode")
    _ax.annotate("the torsion", (v.mode(k_t).frequency_cm1, pushes[("methanol", k_t)][1]), xytext=(8, 4),
                 textcoords="offset points", fontsize=8)
    _ax.annotate("the C-O stretch", (stretch.frequency_cm1, pushes[("methanol", k_s)][1]), xytext=(8, 4),
                 textcoords="offset points", fontsize=8)
    _ax.set_xlabel(r"frequency (cm$^{-1}$)")
    _ax.set_ylabel(r"$\delta Q / Q_{\mathrm{zp}}$")
    _ax.set_title("the Raman step under each rule, in each mode's own zero-point amplitude", fontsize=10)
    _ax.legend(fontsize=7)
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A14. Compare modes that share a frequency

    Within a degenerate pair, several choices of perpendicular mode directions describe the same two-dimensional motion. The strength assigned to each member can change with the chosen directions while their sum stays fixed.

    In the following cells, rotate the CO₂ bend pair, compare the summed intensity, then align the isotope-substituted methanol modes with the reference.

    [Detailed equations, settings and checks](#f1c10231)
    """)


@app.cell
def _(
    Path,
    co2_data,
    co2_folder,
    json,
    np,
    one_epsilon,
    openable,
    oxy,
    v,
    w,
    xr,
):
    # (1) THE SETS THE RECORD STATES: the methanol none, the CO2's bend pair
    assert v.degenerate_sets == ()
    (bend,) = w.degenerate_sets
    assert bend.modes == (1, 2) and w.mode(1).degenerate_partners == (2,) and w.mode(3).degenerate_partners == ()
    _co2_rows = json.loads(Path(openable(co2_folder)[0]).read_text())["degenerate_sets"]
    assert _co2_rows == [{"modes": [1, 2], "frequency_cm1": bend.frequency_cm1, "spread_cm1": bend.spread_cm1}]
    assert xr.load_dataset(co2_data, group="modes/degenerate_sets").member_mode.values.tolist() == [[1, 2]]
    print(f"the CO2's degenerate set: modes {bend.modes}, {bend.frequency_cm1:.3f} cm⁻¹, spread {bend.spread_cm1:.1e} cm⁻¹")

    # (2) WHY, BY HAND: a quarter turn about the O-O axis through the carbon, each oxygen on itself
    _r_co2 = np.asarray(w.positions_ang, dtype=float)
    _axis = (_r_co2[oxy[0]] - _r_co2[oxy[1]]) / np.linalg.norm(_r_co2[oxy[0]] - _r_co2[oxy[1]])
    _quarter = np.outer(_axis, _axis) + np.cross(np.eye(3), _axis)   # Rodrigues at 90 degrees: u u^T + [u]x
    assert one_epsilon(_quarter @ _quarter.T, np.eye(3))
    _m_ox = np.asarray(w.masses_amu)[oxy]


    def _carried_overlap(k, l):
        # mode k's overlap, in the mass metric, with mode l carried by the quarter turn
        Lk = np.asarray(w.mode(k).eigenvector_canonical_per_amu12)
        Ll = np.asarray(w.mode(l).eigenvector_canonical_per_amu12)
        return float(np.sum(_m_ox[:, None] * Lk * (Ll @ _quarter.T)))


    assert abs(abs(_carried_overlap(1, 2)) - 1) < 1e-6                # one bend carried wholly onto the other
    assert all(abs(abs(_carried_overlap(k, k)) - 1) < 1e-6 for k in (3, 4))  # each stretch on itself
    print(f"a quarter turn about the axis carries bend 2 onto bend 1 (overlap {_carried_overlap(1, 2):+.4f}) "
          f"and each stretch onto itself ({_carried_overlap(3, 3):+.4f}, {_carried_overlap(4, 4):+.4f})")
    return (bend,)


@app.cell
def _(bend, co2_folder, infrared_view, math, np, one_epsilon, w):
    # Turn the two bend patterns toward the observation axis.
    # (3) TURNED TOWARD x: c_i = x . dmu/dQ_i from the free atoms' infrared along x (A10)
    _ir_x = infrared_view(co2_folder, direction="x")
    _row_x = {r.index_1based: r for r in _ir_x.modes}
    _dmu = np.array([_row_x[k].dmu_dq_e_per_amu12 for k in bend.modes])
    _turned = w.with_set_turned(bend.modes, _dmu[:, 0])
    _pair_rows = [k - 1 for k in bend.modes]
    _R = _turned.mode_coefficients[np.ix_(_pair_rows, _pair_rows)]       # each turned mode on the modes as diagonalised
    _dmu_turned = _R @ _dmu                                           # a combination's dipole change: the same combination
    assert abs(_dmu_turned[1, 0]) <= 1e-12 * abs(_dmu_turned[0, 0])
    assert math.isclose(_dmu_turned[0, 0] ** 2, float(np.sum(_dmu[:, 0] ** 2)), rel_tol=1e-12)
    assert all(abs(_turned.mode(k).frequency_cm1 - bend.frequency_cm1) <= bend.spread_cm1 for k in bend.modes)
    assert one_epsilon(_turned.mode(3).eigenvector_canonical_per_amu12, w.mode(3).eigenvector_canonical_per_amu12)

    # (4) THE PAIR'S TOTAL ALONG x, whatever the turn
    (_pair_total,) = _ir_x.degenerate_set_totals
    assert _pair_total[0] == bend.modes
    assert math.isclose(_pair_total[1], sum(_row_x[k].intensity_km_mol for k in bend.modes), rel_tol=1e-12)
    # ... the same from any per-mode numbers a script holds, by the one door
    from molbuilder.postprocess import degenerate_set_totals
    assert degenerate_set_totals({k: r.intensity_km_mol for k, r in _row_x.items()}, w.degenerate_sets) == (_pair_total,)
    _share = _dmu_turned[:, 0] ** 2 / np.sum(_dmu_turned[:, 0] ** 2)
    print(f"along x, as the run turned them: bend 1 {_row_x[1].intensity_km_mol:.4g}, bend 2 {_row_x[2].intensity_km_mol:.4g} km/mol; "
          f"turned toward x: {_share[0]:.3f} and {_share[1] + 0.0:.1e} of the pair's {_pair_total[1]:.4g} km/mol")


@app.cell
def _(
    O18,
    bend,
    bond_rate,
    match,
    math,
    methanol_13c,
    overlap,
    oxy,
    stretch,
    v,
    w,
):
    # Track the same modes after isotope substitution.
    # (5) ONE OXYGEN 18-O: still on one axis, the pair still a set
    assert [s.modes for s in w.with_masses({oxy[0]: O18}).degenerate_sets] == [bend.modes]

    # (6) A9'S 13C METHANOL, ALIGNED TO THE RESULT
    _aligned = methanol_13c.aligned_to(v)
    _row = _aligned.alignment[stretch.index_1based - 1]
    assert _row.from_modes == (match.index_1based,)
    assert _aligned.mode_coefficients[stretch.index_1based - 1, match.index_1based - 1] == -1.0  # turned over
    assert math.isclose(_row.overlap, -overlap, rel_tol=1e-9)
    assert math.isclose(_row.overlap_with_set, _row.overlap, rel_tol=1e-12)  # in no set: the same
    assert bond_rate(_aligned.mode(stretch.index_1based)) * bond_rate(stretch) > 0
    print(f"13C methanol aligned: mode {stretch.index_1based} from its mode {_row.from_modes[0]}, turned over, overlap "
          f"{_row.overlap:.2f}; dR_CO/dQ {bond_rate(_aligned.mode(stretch.index_1based)):+.4f} against the result's "
          f"{bond_rate(stretch):+.4f}")
    print("every mode's overlap after the alignment:", [round(x.overlap, 3) for x in _aligned.alignment])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="b203b3f2"></a>
    # Software appendix

    Run these cells after the worked examples. They check file identity, input handling, export and exact recovery of a saved frame set. The file examples use the temporary project created during setup.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Compare JSON, NetCDF and labeled arrays for both runs
    """)


@app.cell
def _(
    Path,
    co2_folder,
    hashlib,
    json,
    np,
    openable,
    read_spectra_data,
    run_folder,
    v,
    vibration,
    w,
    xr,
):
    for _x, _folder in ((v, run_folder), (w, co2_folder)):
        _result = Path(openable(_folder)[0])       # the file the Results tab opens in the run's folder
        _data_file = _result.with_suffix(".nc")    # <name>.spectra.nc beside it
        assert _x.run == _folder and Path(_x.read_path) == _folder
        assert _x.result_sha256 == hashlib.sha256(_result.read_bytes()).hexdigest()
        # ONE RECORD: the data file read as a vibration has the JSON's sha256 ...
        assert vibration(_data_file).result_sha256 == _x.result_sha256
        # ... and read as data, the JSON's numbers exactly
        _record, _data = json.loads(_result.read_text()), read_spectra_data(_data_file)
        for _key in ("frequency_cm1", "eigenvector_canonical"):
            assert np.array_equal([m[_key] for m in _data["modes"]], [m[_key] for m in _record["modes"]])
        assert np.array_equal(_data["hessian_eh_per_bohr2"], _record["hessian_eh_per_bohr2"])
        # ... and read by xarray as labelled arrays, the same numbers, each variable with its unit and meaning
        _modes_ds = xr.load_dataset(_data_file, group="modes")
        assert np.array_equal(_modes_ds.frequency_cm1.values, [m["frequency_cm1"] for m in _record["modes"]])
        assert np.array_equal(_modes_ds.eigenvector_canonical_per_amu12.sel(mode=1).values,
                              _record["modes"][0]["eigenvector_canonical"])
        _held = sorted(set(range(len(_x.element_symbols))) - set(_x.free_atom_idxs))
        print(f"{_result.name}: schema {_record['schema_version']}, {_record['engine']}, sha256 {_x.result_sha256[:16]}...")
        print("  atoms:", " ".join(f"{e}{i}" for i, e in enumerate(_x.element_symbols)), "-- held:", _held or "none")
        print("  modes (cm⁻¹):", ", ".join(f"{m.index_1based}: {m.frequency_cm1:.1f}" for m in _x.modes))
        print("  the record's temperature:", _x.record_temperature_k, "K")
        print(f"  as labelled arrays: {', '.join(list(_modes_ds.data_vars)[:4])}, ...; frequency_cm1 in "
              f"{_modes_ds.frequency_cm1.attrs['units']}, '{_modes_ds.frequency_cm1.attrs['long_name']}'")
    print("\nthe methanol's relaxation record:", v.relaxation_calculation, "--", v.relaxation_said)
    _contract = w.relaxation_calculation["contract"]
    print("the CO2's:", w.relaxation_calculation["source"], "--", _contract["basis_size"], _contract["xc_authors"],
          f"{_contract['mesh_cutoff']:g} Ry mesh")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Resolve run paths and check which mode numbers the reader accepts
    """)


@app.cell
def _(Path, np, openable, refused, run_folder, tree, v, vibration):
    # WHICH RUN A FOLDER NAMES, SAID: the stage's folder and the calculation's are read as the run they name -- the
    # same run, the same record -- and v.said says which; the run's own folder and a result file say nothing
    _run_name = run_folder.relative_to(run_folder.parents[2]).as_posix()        # methanol/01_freq/run-0
    print()
    for _where in (run_folder.parent, run_folder.parents[1]):
        _x = vibration(_where)
        assert _x.run == run_folder and _x.result_sha256 == v.result_sha256
        assert [m.frequency_cm1 for m in _x.modes] == [m.frequency_cm1 for m in v.modes]
        assert len(_x.said) == 1 and _x.said[0].startswith(f"read {_run_name}, ")
        print(f"vibration({_where.relative_to(tree)}).said: {_x.said[0]}")
    assert v.said == () and vibration(Path(openable(run_folder)[0])).said == ()
    # A MODE'S NUMBER IS A WHOLE NUMBER: an integer of any kind, numpy's too -- never a float, a truth value or a text;
    # a refusal quotes what it was given one way, numpy's float as the plain number it holds (units.given_words)
    assert v.mode(np.int64(2)) is v.mode(2)
    for _wrong in (2.0, np.float64(2.0), True, "2"):
        print(f"refused, v.mode({_wrong!r}):", refused(lambda: v.mode(_wrong)))
    assert refused(lambda: v.mode(np.float64(2.0))) == refused(lambda: v.mode(2.0))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Check how chained mode-selection operations combine
    """)


@app.cell
def _(k_t, order, v):
    # A SELECTION'S STEPS, each on what the step before left: from 400 cm⁻¹ up, the torsion added back, the
    # highest mode dropped -- against the same steps done here on the list
    _steps = v.mode_selection().window(400.0, None).add([k_t]).drop([order[-1]])
    _by_hand = [k for k in order if v.mode(k).frequency_cm1 >= 400.0 or k == k_t]
    assert _steps.final() == [k for k in _by_hand if k != order[-1]]
    # ... and only: of what the steps before left, only those listed -- after the window, the torsion is gone
    assert v.mode_selection().only([k_t, order[-1]]).final() == [k_t, order[-1]]
    assert v.mode_selection().window(400.0, None).only([k_t, order[-1]]).final() == [order[-1]]
    print("a longer selection:", _steps)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Check the distribution type returned after adding a quantum
    """)


@app.cell
def _(dist, photon):
    assert isinstance(photon.distribution.base, dist.QuantumAdded)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Compare frame numbers in messages with array indices
    """)


@app.cell
def _(N3, SEED, stiff, v, warm):
    _snaps = v.motion(warm, modes=stiff).sample(4000, seed=SEED, antithetic=False)
    _largest = _snaps.bond_stretches.largest
    # THE SENTENCE COUNTS FRAMES FROM 1, the arrays from 0 (engines/vibration-frames.md § 5)
    assert f"at frame {_largest[0] + 1} of {N3 + 1}," in _snaps.said[-1]
    print("the set's sentence:", _snaps.said[-1])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Read the infrared result through its stage folder
    """)


@app.cell
def _(co2_folder, infrared_view, iz, tree):
    # THE VIEW FROM THE STAGE'S FOLDER: the run it names, the same numbers -- and which run, first in its said
    co2_run_name = co2_folder.relative_to(co2_folder.parents[2]).as_posix()    # CO2/01_freq/run-0
    _from_stage = infrared_view(co2_folder.parent)
    assert [x.intensity_km_mol for x in _from_stage.modes] == [x.intensity_km_mol for x in iz.modes]
    assert _from_stage.said[0].startswith(f"read {co2_run_name}, ") and not any(s.startswith("read ") for s in iz.said)
    print(f"from {co2_folder.parent.relative_to(tree)}, the infrared view said first: {_from_stage.said[0]}")
    return (co2_run_name,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Verify the checksums of the Raman input files
    """)


@app.cell
def _(co2_folder, co2_raman, hashlib):
    # THE TWO FILES IT WAS READ FROM, by their sha256
    for _named in co2_raman.derived_from:
        assert _named["sha256"] == hashlib.sha256((co2_folder / _named["name"]).read_bytes()).hexdigest()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Check the stage path and an invalid laser wavelength
    """)


@app.cell
def _(
    co2_folder,
    co2_raman,
    co2_run_name,
    np,
    raman_view,
    refused,
    strength,
    tree,
):
    # FROM THE STAGE'S FOLDER: the same view, which run said first -- and what that run's view refuses names it first
    _from_stage = raman_view(co2_folder.parent, laser_nm=633)
    assert np.array_equal([x.strength_laser_a4_amu for x in _from_stage.modes], strength)
    assert _from_stage.said[0].startswith(f"read {co2_run_name}, ") and not any(s.startswith("read ") for s in co2_raman.said)
    _said = refused(lambda: raman_view(co2_folder.parent, laser_nm=-5))
    assert _said.startswith(_from_stage.said[0] + ": ")
    print(f"from {co2_folder.parent.relative_to(tree)}, the Raman view said first: {_from_stage.said[0]}")
    print("refused, a laser of -5 nm from the stage's folder:", _said)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Check how invalid displacement rules are reported
    """)


@app.cell
def _(co2_modes, co2_raman, delta, raman_step_q, raman_step_words, refused):
    _L = co2_modes[co2_raman.modes[-1].index_1based].eigenvector_canonical_over_atoms_per_amu12
    # A RULE THAT IS NEITHER, and the zero-point rule without its fraction: refused by both, in one wording
    for _rule in ("half", "zero_point_fraction"):
        _by_q = refused(lambda: raman_step_q(_rule, _L, delta_ang=delta, frequency_cm1=1000.0, has_imag=False))
        _by_words = refused(lambda: raman_step_words(_rule, delta_ang=delta))
        assert _by_q == _by_words
        print("refused:", _by_q)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A13. Export and reopen the CO₂ results

    The exported files preserve the spectral results and identify the run used to construct the Raman view.

    In the following cells, write the files to a temporary directory, reopen them, then exercise the supported paths and error cases.

    [Detailed equations, settings and checks](#d208ea47)
    """)


@app.cell
def _(
    Path,
    antisym,
    co2_calc,
    co2_folder,
    co2_raman,
    export,
    one_epsilon,
    openable,
    read_raman_data,
    strength,
    sym,
    tree,
):
    # A13. Export and reopen the CO₂ results
    co2_copy = tree / "P" / "spectrum" / co2_calc.name                # the calculation's folder, in the temporary tree
    _before = sorted(p.relative_to(co2_copy) for p in co2_copy.rglob("*"))
    result_file = Path(openable(co2_folder)[0])                       # a file inside it names the calculation
    written = export(result_file, tree / "exported", laser_nm=633)
    assert [p.name for p in written.files] == ["CO2.spectra.nc", "CO2.optical.nc", "CO2.raman.nc"]
    assert sorted(p.relative_to(co2_copy) for p in co2_copy.rglob("*")) == _before     # nothing written into it
    for _name in ("CO2.spectra.nc", "CO2.optical.nc"):                # copied as written
        assert (written.path / _name).read_bytes() == (co2_folder / _name).read_bytes()
    # What it holds without, a sentence each: here the steps alone
    assert isinstance(written.said, tuple) and len(written.said) == 1 and "CO2.steps.nc" in written.said[0]
    print(written.path.relative_to(tree), [p.name for p in written.files], f"{written.size:,} bytes")
    for _line in written.said:
        print("note:", _line)
    back = read_raman_data(written.path / "CO2.raman.nc")
    # The view read back is the view composed now: the laser, the step, the cut, every mode's strength and verdict
    assert back["laser_nm"] == 633.0 and back["step"] == co2_raman.step and back["cut"] == co2_raman.cut
    assert back["derived_from"] == [dict(n) for n in co2_raman.derived_from]
    assert [r["index_1based"] for r in back["modes"]] == [x.index_1based for x in co2_raman.modes]
    assert one_epsilon([r["strength_laser_a4_amu"] for r in back["modes"]], strength)
    assert [r["raman_active"] for r in back["modes"]] == [x.raman_active for x in co2_raman.modes]
    # ... AND FROM A FOLDER INSIDE IT, the stage's 01_freq, at a millionth
    loose = export(co2_folder.parent, tree / "exported-loose", laser_nm=633, activity_share=1e-6)
    loose_back = read_raman_data(loose.path / "CO2.raman.nc")
    assert loose_back["cut"]["share"] == 1e-6
    assert [r["index_1based"] for r in loose_back["modes"] if r["raman_active"]] == sorted([antisym, sym])
    print(f"from {co2_folder.parent.relative_to(tree)}, at a millionth: {loose.path.relative_to(tree)}, active in the file:",
          [r["index_1based"] for r in loose_back["modes"] if r["raman_active"]])
    return back, co2_copy, loose, loose_back, result_file, written


@app.cell
def _(
    back,
    co2_copy,
    co2_folder,
    export,
    hashlib,
    loose,
    loose_back,
    methanol_calc,
    read_steps,
    refused,
    result_file,
    tree,
    written,
):
    # Trace each export back to its run and exercise invalid export requests.
    # Which run -- the run the path names: a path inside a run exports that run, a stage's folder its newest run.
    # The carried CO2's stage ran once, so its result file (inside run-0) and 01_freq both name run-0: each
    # export holds run-0's data file as written, and its view cites run-0's result and optical file by sha256
    _run_0 = {name: hashlib.sha256((co2_folder / name).read_bytes()).hexdigest()
              for name in ("CO2.spectra.json", "CO2.optical.nc")}
    for _got, _got_back in ((written, back), (loose, loose_back)):
        assert (_got.path / "CO2.spectra.nc").read_bytes() == (co2_folder / "CO2.spectra.nc").read_bytes()
        assert {n["name"]: n["sha256"] for n in _got_back["derived_from"]} == _run_0
    print(f"both of {co2_folder.relative_to(tree)}: from {result_file.relative_to(tree)} and from "
          f"{co2_folder.parent.relative_to(tree)}, each view citing its result, sha256 {_run_0['CO2.spectra.json'][:12]}...")
    # And says which: a folder that is not the run's own is read as the run it names, and the answer says which run
    assert loose.said[0].startswith("read ") and "the stage's newest run" in loose.said[0], loose.said
    assert not any(s.startswith("read ") for s in written.said), written.said
    print("from the stage's folder, the export said:", loose.said[0])

    # Refused by name, nothing WRITTEN
    for _what, _call in (
            ("a misspelled ask", lambda: export(co2_copy, tree / "exported-refused", lazer_nm=633)),
            ("another kind's ask", lambda: export(co2_copy, tree / "exported-refused", dos_per_orbital=True)),
            ("a laser for the PySCF methanol",
             lambda: export(tree / "P" / "spectrum" / methanol_calc.name, tree / "exported-refused", laser_nm=633))):
        _said = refused(_call)
        assert not (tree / "exported-refused").exists()
        print(f"refused, {_what}: {_said}")
    # The runs' steps: the carried runs keep none, so there is nothing for read_steps to read
    print("refused, read_steps:", refused(lambda: read_steps(co2_folder / "fc")))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B8. Continue a sampling run

    A second block of samples can extend the first when it starts at the correct offset in the random stream. Combine their means in proportion to their sample counts.

    In the next cell, generate consecutive blocks, reopen the saved sets, and compare their combined estimate with one uninterrupted run.

    [Detailed equations, settings and checks](#40415854)
    """)


@app.cell
def _(
    SEED,
    X,
    math,
    mean_ph,
    motion,
    np,
    plt,
    read_frame_set,
    sampling,
    topic_dir,
    tree,
    write_frame_set,
):
    # Cell tags: plot
    # B8. Continue a sampling run
    N7 = 512
    s1 = motion.sample(N7, seed=SEED, antithetic=True)
    _s2 = motion.sample(N7, seed=SEED, antithetic=True, start=N7)
    _whole = motion.sample(2 * N7, seed=SEED, antithetic=True)
    assert np.array_equal(_whole.q_amu12_ang[1:], np.vstack([s1.q_amu12_ang[1:], _s2.q_amu12_ang[1:]]))
    w1 = write_frame_set(topic_dir("P", "structure") / "methanol-photon-a.xyz", s1)
    _w2 = write_frame_set(topic_dir("P", "structure") / "methanol-photon-b.xyz", _s2)
    assert w1.n_frames == _w2.n_frames == N7 + 1
    for _written_set, _part in ((w1, s1), (_w2, _s2)):
        _check = _part.bond_stretches
        _o = (_check.straight_line_stretch_ang / np.asarray(_check.zero_point_width_ang))[1:].max(axis=1)
        # The writer says the bond check's sentence where a snapshot passes a width (B4), the set's farthest
        assert _check.beyond == bool((_o > 1).any()) and set(_check.said) <= set(_written_set.said)
        print(f"{_written_set.path.relative_to(tree)}: {_written_set.n_frames} frames; {(_o > 1).sum()} of {N7} snapshots past "
              f"a width, the farthest {_o.max():.2f}")
        print(*("  " + line for line in _written_set.said), sep="\n")
    _r1, _r2 = read_frame_set(w1.path), read_frame_set(_w2.path)
    _both = np.concatenate([X(_r1)[1:], X(_r2)[1:]])
    _weights = np.concatenate([_r1.weights[1:], _r2.weights[1:]]) / 2    # each set half the whole
    _value, _error = sampling.mean_with_error(*sampling.pair_means(_both, _weights))
    _single = _whole.standard_error(X(_whole))
    assert math.isclose(_value, _single.value, rel_tol=1e-12)
    assert math.isclose(_error, _single.error, rel_tol=1e-12)
    print(f"the two sets end to end: {_value:.6f} ± {_error:.6f};  one set of {2 * N7}: {_single.value:.6f} ± {_single.error:.6f}")

    _fig, _ax = plt.subplots(figsize=(6.4, 3.6))
    _running = np.cumsum(_both) / np.arange(1, len(_both) + 1)
    _ax.plot(np.arange(1, len(_both) + 1), _running, lw=1, label="the running average, set a then set b")
    _ax.axvline(N7, color="0.5", ls="--", lw=1, label="where set b begins")
    _ax.axhline(mean_ph, color="k", lw=1, label="the closed form")
    _ax.set_xlabel("snapshots")
    _ax.set_ylabel(r"$\langle X\rangle$")
    _ax.set_title("more frames later: the same seed drawn further")
    _ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
    return N7, s1, w1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B9. Recover a saved sampling model

    Coordinates alone do not specify their probabilities. Saved weights, mode identities, masses and frequency scale describe how to interpret the geometries.

    In the following cells, reopen a frame set, compare the recorded quantities, then repeat for isotope, frequency and custom-grid variants.

    [Detailed equations, settings and checks](#697e0322)
    """)


@app.cell
def _(N7, SEED, X, moving, np, read_frame_set, s1, w1):
    # B9. Recover a saved sampling model
    r = read_frame_set(w1.path)
    assert type(r).__name__ == "Snapshots" and r.motion is not None
    assert list(r.mode_index_1based) == moving                  # the modes A3 chose, as written
    assert np.array_equal(r.q_amu12_ang, s1.q_amu12_ang)
    assert r.weights[0] == 0.0 and np.array_equal(r.weights[1:], np.full(N7, 1 / N7))
    assert np.array_equal(r.weights, np.array(r.rows.weights))
    assert (r.rows.value("samples"), r.rows.value("seed"), r.rows.value("antithetic")) == (N7, SEED, 1)
    assert np.array_equal(X(r), X(s1))
    assert r.standard_error(X(r)).value == s1.standard_error(X(s1)).value
    assert np.abs(r.written_positions_ang - s1.positions_ang).max() <= 1e-6
    print(r)
    print("its rows:", ", ".join(row["name"] for row in r.rows.structure))
    return (r,)


@app.cell
def _(
    SEED,
    k_s,
    np,
    od,
    od_stretch,
    read_frame_set,
    read_structure,
    scaled,
    topic_dir,
    warm,
    write_frame_set,
):
    # Reopen frame sets with modified masses and frequency scales.
    # A set at other masses: CH3OD's O-D stretch (A9), its own three frames at 300 K, written and read back
    _w_od = write_frame_set(topic_dir("P", "structure") / "methanol-OD-stretch.xyz", od_stretch.bind(warm).frames(3))
    _pair_od, _, _ = read_structure(_w_od.path)
    assert _pair_od.get_channel("mass_amu").data == {i: float(mm) for i, mm in enumerate(od.masses_amu)}
    _r_od = read_frame_set(_w_od.path)                             # the run reopened, brought to the set's masses
    assert type(_r_od).__name__ == "Frames" and _r_od.rows.value("mass_source") == od.mass_source
    assert _r_od.mode_distribution.mode.frequency_cm1 == od_stretch.frequency_cm1
    assert np.array_equal(_r_od.mode_distribution.mode.vibration.masses_amu, od.masses_amu)
    assert np.abs(_r_od.positions_ang - od_stretch.bind(warm).frames(3).positions_ang).max() <= 1e-6
    print(f"\n{_w_od.path.name}: mode {_r_od.mode_distribution.mode.index_1based} at "
          f"{_r_od.mode_distribution.mode.frequency_cm1:.2f} cm⁻¹ -- {_r_od.rows.value('mass_source')}")
    # ... and snapshots of CH3OD's stiff modes: read back on their motion at those masses, the file's frames
    _sn_od = od.motion(warm, modes=od.mode_selection().drop([1])).sample(64, seed=SEED, antithetic=True)
    _w_sn = write_frame_set(topic_dir("P", "structure") / "methanol-OD-snapshots.xyz", _sn_od)
    _r_sn = read_frame_set(_w_sn.path)
    assert _r_sn.motion.vibration.mass_source == od.mass_source and np.array_equal(_r_sn.q_amu12_ang, _sn_od.q_amu12_ang)
    assert np.abs(_r_sn.written_positions_ang - _sn_od.positions_ang).max() <= 1e-6
    print(f"{_w_sn.path.name}: {_r_sn.samples} snapshots, read back at {_r_sn.motion.vibration.mass_source}")
    # ... AND A SET AT A FREQUENCY SCALE (A2): its frequency_scale row, read back on the scaled mode
    _w_sc = write_frame_set(topic_dir("P", "structure") / "methanol-stretch-scaled.xyz", scaled.mode(k_s).bind(warm).frames(3))
    _r_sc = read_frame_set(_w_sc.path)
    assert _r_sc.rows.value("frequency_scale") == scaled.frequency_scale == _r_sc.mode_distribution.mode.vibration.frequency_scale
    assert _r_sc.mode_distribution.mode.frequency_cm1 == scaled.mode(k_s).frequency_cm1
    assert np.allclose(_r_sc.q_amu12_ang, scaled.mode(k_s).bind(warm).frames(3).q_amu12_ang, rtol=0, atol=1e-12)
    print(f"{_w_sc.path.name}: mode {k_s} read back at {_r_sc.mode_distribution.mode.frequency_cm1:.2f} cm⁻¹, "
          f"its frequency_scale row {_r_sc.rows.value('frequency_scale')}")


@app.cell
def _(
    np,
    one_epsilon,
    plt,
    r,
    read_frame_set,
    s1,
    topic_dir,
    v,
    warm,
    write_frame_set,
):
    # Cell tags: plot
    # Save a custom coordinate grid together with its weights.
    # A set of your own, the writer's second form: a grid over modes 2 and 3 (this methanol's: the stretch is
    # mode 3), the product of each mode's own three frames at 300 K -- each frame R0 + q2 L2 + q3 L3, its weight
    # the product of the two weights
    _fa, _fb = v.mode(2).bind(warm).frames(3), v.mode(3).bind(warm).frames(3)
    _pairs = [(qa, qb) for qa in _fa.q_amu12_ang[:, 0] for qb in _fb.q_amu12_ang[:, 0]]
    _grid = [v.displaced({2: qa, 3: qb}) for qa, qb in _pairs]
    _grid_weights = [wa * wb for wa in _fa.weights for wb in _fb.weights]
    _w_grid = write_frame_set(
        topic_dir("P", "structure") / "methanol-m2xm3.xyz", _grid, _grid_weights, vibration=v,
        rows=[{"name": "sampling_rule", "value": "gauss-hermite x gauss-hermite",
               "note": "modes 2 and 3 thermal at 300 K, each its own 3-point rule"},
              {"name": "assumptions", "value": "Harmonic modes 2 and 3, thermal at 300 K, independent; every other mode "
                                               "at the relaxed geometry; exact to degree 5 in each mode"}],
        frame_rows=[[{"name": "q2_amu12_ang", "value": qa, "note": "position along mode 2"},
                     {"name": "q3_amu12_ang", "value": qb, "note": "position along mode 3"}] for qa, qb in _pairs])
    _r_grid = read_frame_set(_w_grid.path)
    assert type(_r_grid).__name__ == "FrameSet" and _w_grid.n_frames == len(_pairs)
    assert one_epsilon(_r_grid.weights, _grid_weights)                           # your weights, as given
    assert np.abs(np.asarray(_r_grid.positions_ang) - np.asarray(_grid)).max() <= 1e-6  # the structure file's 1e-6 Å
    print(f"\n{_w_grid.path.name}: a {_r_grid.rows.value('sampling_rule')} grid, {_w_grid.n_frames} frames, weights "
          f"{np.round(_r_grid.weights, 4)}")
    print(*("  " + line for line in _w_grid.said), sep="\n")

    _on_file = np.linalg.norm(r.written_positions_ang - r.written_positions_ang[:1], axis=2).max(axis=1)
    _fig, _ax = plt.subplots(figsize=(6.4, 3.6))
    _frames = np.arange(len(r.weights))
    _ax.plot(_frames[:65], _on_file[:65], "o-", ms=3, lw=1, label="the file's own geometries")
    _ax.plot(_frames[:65], s1.max_atom_displacement_ang[:65], "x", ms=4, label="in memory")
    _ax.set_xlabel("frame (0: the relaxed geometry)")
    _ax.set_ylabel("largest single-atom move (Å)")
    _ax.set_title("a set written and read back: frame by frame")
    _ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Detailed derivations and implementation notes

    Section numbers match the walkthrough. These notes retain the equations, numerical settings, exceptions and references for each calculation.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="aeb9d0f4"></a>
    <a id="notes-A1"></a>

    ### Notes for A1. Count the independent vibrations

    A vibrational calculation approximates the energy near a geometry by its curvature, the Hessian. A harmonic frequency describes vibration around a stationary point: forces should vanish on atoms allowed to move. In a partial-Hessian calculation, the held atoms may carry constraint forces (`science/normal-modes.md` § 4; § 6, R5). After mass weighting, the surviving rigid motions are projected out and the Hessian is diagonalized to give frequencies and mode shapes. If atoms are held fixed, the calculation uses the free-atom block of the full system's Hessian: held atoms still affect the energy and forces, but do not move in the modes (`science/normal-modes.md` § 3; `engines/vibration.md` § 4).

    ### Counting the vibrational modes

    Let $G$ map the six coefficients of whole-body translation and rotation to Cartesian displacements of all atoms. Let $G_H$ contain the rows for held atoms, $G_A$ the rows for free atoms, and let the columns of $Z_H$ span the null space of $G_H$. Then the surviving whole-body motions and the vibrational count are

    $$
    \begin{aligned}
    Z_H &\text{ spans } \operatorname{null}(G_H),\\
    n_{\mathrm{rigid}} &= \operatorname{rank}(G_A Z_H),\\
    n_{\mathrm{vib}} &= 3N_A - n_{\mathrm{rigid}}.
    \end{aligned}
    $$

    The rank counts only motions that leave every held atom fixed and move at least one free atom. The implementation uses a $10^{-3}$ Å displacement threshold for this numerical rank (`science/normal-modes.md` § 3.1). For the isolated molecules shown here, this geometric rule handles free, linear, and partially held systems without selecting a case by molecule type.

    - **Methanol:** six free atoms; six independent whole-body motions are removed, leaving $18-6=12$ modes.
    - **CO₂:** the carbon is held and both oxygens are free; rotation about the held carbon's molecular axis moves no atom, while two perpendicular turns survive, leaving $6-2=4$ modes.

    ### The result and its provenance

    `vibration(path)` reads a vibration run from its folder or either result file and returns its modes in the input atom order (`engines/vibration-record.md` § 6). The run writes one record in JSON and NetCDF forms:

    - The NetCDF file stores the JSON file's SHA-256, so both paths identify the same result.
    - `read_spectra_data` reads frequencies, eigenvectors, and force constants back with the JSON values; `xarray` exposes the NetCDF variables with labels and units (`model/datafiles.md` § 9.2).
    - When a run folder is read, `v.result_sha256` fingerprints its JSON. `v.relaxation_calculation` records the settings used for the geometry's relaxation when available. A frame set can carry this provenance so a later calculation can use the relaxation settings. The carried PySCF methanol lacks this record; the SIESTA CO₂ has one.
    - `v.read_path` is the supplied path and `v.run` is the resolved run folder. If a stage or calculation folder resolves to a run, `v.said` names that run (`engines/vibration-frames.md` § 1).

    ### Interpreting the frequencies

    A negative wavenumber marks an imaginary mode: locally, the reported geometry curves downhill along that mode and is not a minimum in that direction. Neither carried run has an imaginary mode. The helper `is_imaginary` applies this sign rule (`engines/vibration-record.md` § 2).

    Mode numbers are one-based integers. The API accepts integer types (including NumPy integers) and refuses floats, booleans, and text instead of silently converting them (`engines/vibration-frames.md` § 9.1). A1 checks the mode count. The software appendix checks the file round trip and mode-number input handling.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="5c3fd811"></a>
    <a id="notes-A2"></a>

    ### Notes for A2. Read a mode as an atomic displacement

    For background on comparing calculated frequencies with experiment and choosing scale factors, see the [NIST frequency scaling notes](https://cccbdb.nist.gov/vibnotesx.asp).

    A mode is a frequency $\tilde\nu$ paired with a mass-normalized displacement pattern $\mathbf L_A$. The normal coordinate $Q$ (amu$^{1/2}$·Å) moves atom $A$ by $Q\mathbf L_A$, where $\mathbf L_A$ is in amu$^{-1/2}$. The normalization is $\sum_A m_A\lvert\mathbf L_A\rvert^2=1$ over the free atoms; held atoms have zero displacement.

    ### Amplitude, motion, and energy

    The record derives several useful quantities from the frequency, eigenvector, and masses (`engines/vibration-record.md` § 3):

    - **Zero-point amplitude:** $Q_{\mathrm{zp}}=\sqrt{\hbar/(2\omega)}$, with $\omega=2\pi c\tilde\nu$. It is the ground-state spread of the normal coordinate (`science/vibrational-averaging.md` § 2b.1).
    - **Atomic zero-point moves:** $Q_{\mathrm{zp}}\mathbf L_A$; the largest move identifies which atom moves furthest.
    - **Motion share:** $p_A=m_A\lvert\mathbf L_A\rvert^2$. The shares sum to one and can be grouped by element or species label.
    - **Reduced mass and modal force constant:** $\mu=1/\sum_A\lvert\mathbf L_A\rvert^2$ and $k=\mu\omega^2$. This is the mode's force constant in Gaussian's convention, not an individual bond constant.
    - **Zero-point energy:** $\tfrac12\sum_k hc\tilde\nu_k$ across the real modes.

    The A2 example recomputes these quantities using SciPy constants and compares them with the record. Its relative tolerance accounts for the different CODATA editions used by molbuilder and SciPy; sums and ratios built from the same record are checked to one epsilon (`engines/vibration-frames.md` § 6.1).

    ### From a coordinate to a geometry

    The displacement and geometry follow one rule for every mode and every frame:

    $$
    \mathbf u_A=Q\mathbf L_A,\qquad
    \mathbf R_A(Q)=\mathbf R_A^0+Q\mathbf L_A.
    $$

    `m.displacement(q)` returns the moves; `m.coordinate(moves)` projects moves back onto $Q$; `m.displaced(q)` returns the geometry. For several modes, `v.displaced({k: q_k, ...})` adds their displacements: $\mathbf R_A=\mathbf R_A^0+\sum_k Q_k\mathbf L_{k,A}$.

    ### Frequency scaling

    A frequency scale is an empirical adjustment sometimes used to reduce systematic harmonic overestimation; it is an approximation, not a recalculation of the Hessian (`science/vibrational-averaging.md` § 2b.1). `m.with_frequency(ν′)` changes one mode's frequency-derived quantities, while `v.with_frequency_scale(f)` applies the same factor to every mode. The original frequency remains available as `result_frequency_cm1`; mass changes and frequency scales compose (A9). This cell illustrates a factor of 0.96.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="1c384d36"></a>
    <a id="notes-A3"></a>

    ### Notes for A3. What changes at 300 K?

    In equilibrium at temperature $T$ a mode's coordinate is a bell curve of spread $\sigma$,

    $$
    \sigma^2 = Q_{\mathrm{zp}}^2\,(2\bar n + 1), \qquad \bar n = \frac{1}{e^{hc\tilde\nu/k_BT} - 1},
    $$

    $\bar n$ its mean number of quanta (science § 2d.3). The cell computes both from CODATA's constants and holds them, within $10^{-8}$, against:

    - what the toolkit gives when it binds the thermal state to each mode, `m.bind(states.thermal(temperature_k=300))`;
    - the row the record stores at 300 K, `m.thermal` — the run wrote it at a list of temperatures from 0 K up;
    - the mode's own oscillator, `m.oscillator` — an `Oscillator` (`engines/vibration-frames.md` § 9.1), which also turns a mean number of quanta back into its temperature.

    A state asked with no temperature, `states.thermal()`, takes the record's and says so; `s.atom_rms_ang` is each atom's r.m.s. move in it.

    **The softest mode is warm.** The cell prints how many quanta each mode holds: the stiff modes sit at their zero-point motion, the softest does not. It is **the torsion about the C–O bond, the hydroxyl hydrogen turning** — most of its motion on that one atom (A2's figure), the methyl hydrogens a little each.

    **Its harmonic width is a model.** A torsion is a hindered rotation, outside the harmonic picture (science § 7, item 1). The cell says by how much, from the run:

    - `m.bind(state).frames(3)` is the mode's own set of three frames, at $0$ and $\pm\sqrt3\,\sigma$, which average any response over the bell curve exactly up to degree 5 (science § 5.1; B10);
    - **frames are counted two ways**: the arrays from 0, `[0]` the first frame, and molbuilder's sentences from 1, *frame k of n* — `f3.positions_ang[1]` below is a sentence's *frame 2 of 3* (`engines/vibration-frames.md` § 5, *Two ways of counting frames*);
    - the cell measures how far the outer frames twist the H–C–O–H dihedral and stretch the O–H bond. A frame moves every atom on a straight line, $Q\,\mathbf L_A$, where the real torsion turns it on an arc; A5's bond check says the same in its own words;
    - one photon on it — of a sample at 300 K, the molecules that took up one quantum of the mode — adds that one quantum, and the mode then holds well under 1 eV on average. 1 eV is science § 7 item 1's mark of where the harmonic picture may hold, and the torsion stays under it: the mark is a mark, not a bound.

    **Which modes Part B moves.** Any mode may move in a frame set; which ones is the person's choice (science § 2c.5). The soft modes are where the choice matters: their frequencies are the least certain, they move the atoms furthest, and the bond check (A5) says where their frames leave the harmonic picture. This notebook leaves the torsion out of Part B's snapshots, so that the model response there is averaged over near-harmonic motion; the choice is said, and each set records it.

    A selection is made in steps (`engines/vibration-frames.md` § 3.1):

    - `v.mode_selection()` starts as every real mode;
    - `.window(low, high)`, `.only([...])`, `.add([...])` and `.drop([...])` each act on what the step before left, and `.final()` lists what is kept;
    - `v.motion(state, modes=selection)` then moves those modes alone, each in the state given.

    Here: every real mode but the torsion, `v.mode_selection().drop([k_t])`. The cell also checks a longer selection's steps against the same steps done on the list by hand.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="a2185a08"></a>
    <a id="notes-A4"></a>

    ### Notes for A4. Identify the C–O stretch

    Part B puts one photon on a **stiff** mode — one that sits at its zero-point motion at 300 K (science § 2e.2's table), where the harmonic picture holds best. It is found from the run, never typed: the mode whose motion changes the C–O bond length most per unit $Q$,

    $$
    s_{\mathrm{CO}} = \frac{d\lvert\mathbf R_{\mathrm C} - \mathbf R_{\mathrm O}\rvert}{dQ} = (\mathbf L_{\mathrm C} - \mathbf L_{\mathrm O})\cdot\hat{\mathbf u}_{\mathrm{CO}},
    $$

    $\hat{\mathbf u}_{\mathrm{CO}}$ the bond's direction. The same number comes two other ways, each checked here:

    - as **the projection of a derivative onto a mode**, $\partial X/\partial Q = \sum_k (\partial X/\partial\mathbf R_k)\cdot\mathbf L_k$ (`projected_on_mode`, the one rule PySCF's infrared and Raman are projected by, `engines/vibration-record.md` § 2), with $X$ the bond length, whose derivative is $\hat{\mathbf u}$ on C and $-\hat{\mathbf u}$ on O;
    - as the bond check's own change per unit $Q$ for the C–O bond (`m.bond_change_per_q_per_amu12`, A5).

    Its infrared intensity is read from the run (`infrared_view`, A6).

    **Which way each mode points** (`engines/vibration.md` § 4.5). An eigenvector is fixed only up to its sign — $\mathbf L$ and $-\mathbf L$ are one motion, half a period apart — so molbuilder states each mode by one rule: of its components, atom by atom in your order, x, y, z, the first within 1 % of the largest is positive. A run made again states every mode the same way, and so every signed number along it: $s_{\mathrm{CO}} > 0$ below means the C–O bond lengthens as $Q$ grows. The cell checks the rule on every mode; A9 checks it at other masses, where a mode can come out the other way.

    **The harmonic picture, read for it.** With one photon on it the mode holds well under 1 eV — science § 7 item 1's mark, which A3's torsion stays under too: a mark, not a bound. Its photon set's largest move and the C–O change it makes are printed, to be read against the bond.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="30d5f68b"></a>
    <a id="notes-A5"></a>

    ### Notes for A5. Check how much a straight displacement bends the geometry

    A normal mode is a first-order displacement pattern. Turning and bending motions follow curved paths, but a frame moves each atom along a straight line, $\mathbf R^0+Q\mathbf L$ (`science/vibrational-averaging.md` § 2b.6). The difference matters when a large transverse displacement changes a bond length even if the mode is mostly a bend or torsion.

    For a bond of length $r$ and direction $\hat{\mathbf e}$, define $\Delta\mathbf L=\mathbf L_a-\mathbf L_b$, its component along the bond $s=\Delta\mathbf L\cdot\hat{\mathbf e}$, and its transverse component $\Delta\mathbf L_\perp=\Delta\mathbf L-s\hat{\mathbf e}$. The bond length in a straight-line frame is

    $$
    \begin{aligned}
    r(Q) &= \left\lVert r\hat{\mathbf e}+Q\Delta\mathbf L\right\rVert\\
         &= r+sQ+\frac{Q^2\lVert\Delta\mathbf L_\perp\rVert^2}{2r}+O(Q^3),\qquad Q\to0.
    \end{aligned}
    $$

    The quadratic term is the leading geometric stretch introduced by transverse motion. The exact correction relative to the first-order bond change is nonnegative, because a vector's length is at least its projection along the original bond: $r(Q)-(r+sQ)\ge0$.

    The notebook compares this straight-line excess with the bond's harmonic zero-point width,

    $$
    w_{ab}=\sqrt{\sum_{k\in\mathrm{real}} s_k^2 Q_{\mathrm{zp},k}^2},
    $$

    where independent mode coordinates contribute in quadrature. This width is a ground-state scale and does not depend on temperature. A stretch comparable to or larger than the width is a caution that the sampled geometry is leaving the locally harmonic picture; it is not a universal pass/fail boundary.

    The carried-run example checks the torsion and C–O stretch at 300 K. Bond identification follows the toolkit's covalent-radius rule, and the same diagnostic is available for mode frames, snapshots, probe nodes, or chosen coordinates (`engines/vibration-frames.md` § 4.1). The figure separates the first-order bond motion from the extra straight-line stretch.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="269ac766"></a>
    <a id="notes-A6"></a>

    ### Notes for A6. Which modes couple to light?

    **What an infrared strength is.** A band absorbs infrared light when the vibration moves charge. The quantity is the change of the molecule's dipole $\boldsymbol\mu$ along the mode, $d\boldsymbol\mu/dQ$, a vector in D/(Å·amu½) (`engines/vibration.md` § 4.6). Light whose field points along $\hat{\mathbf e}$ is absorbed in proportion to $(\hat{\mathbf e}\cdot d\boldsymbol\mu/dQ)^2$. A free molecule tumbles and meets the field at every angle, $\langle\cos^2\theta\rangle = 1/3$, so its strength is the orientation average (derived in `science/vibrational-optical-response.md` § 2.3):

    $$
    \begin{aligned}
    &I = 42.2561\ \Bigl\lvert\frac{d\boldsymbol\mu}{dQ}\Bigr\rvert^2\ \text{km/mol}, \\
    &A(\hat{\mathbf e}) = 3\times 42.2561\ \Bigl(\hat{\mathbf e}\cdot\frac{d\boldsymbol\mu}{dQ}\Bigr)^2 \ \text{for a molecule held in one orientation}.
    \end{aligned}
    $$

    - The mean of the three axes' $A$ gives $I$ back.
    - The prefactor is CODATA's $N_A/12\varepsilon_0c^2$ in these units, 42.25606, rounded as Gaussian and ORCA print it; the cell computes it.
    - PySCF computes the dipole's derivative with respect to every atom's position and projects it onto each mode by the one rule of A4; the record keeps the vector and the intensity.

    **How this run computed them** — the cell's first line. With Raman on, the infrared rides the Raman calculation's sweep: each atom pushed ±0.005 Å along x, y and z, the dipole and the polarizability read at every push (`ir_route` and `raman_route` both `finite-difference`). The analytic infrared runs only when infrared is the only strength asked for and no atom is held.

    **Which modes are active.** One rule decides it, for both channels and both engines: a mode is active when its strength is above a share of the strongest real mode's — the share yours, `activity_share`, a ten-thousandth by default, asked when the results are read, no run again — in a channel that holds a band, its strongest above the **band floor**, $10^{-3}$ in the channel's unit. `engines/vibration.md` § 6.6 states the rule; `engines/vibration-postprocessing.md` § 3 reads its answer — the `cut`, the `band`, and the word `found`. The cell writes the rule out in numpy and holds to it:

    - both of molbuilder's answers, `infrared_view(run, activity_share=s)` and `activity_classes(modes, activity_share=s)`, at three shares;
    - the classes the record stores, at the default share.

    **The molecule's symmetry.** Methanol has one mirror plane — the plane of its C, O and hydroxyl H. Each mode is either symmetric under it (its dipole change lies in the plane) or antisymmetric (its dipole change points across it). The cell checks every mode to the precision the run's patterns hold the mirror, $10^{-4}$ (measured 4·10⁻⁵): the geometry is symmetric to 10⁻¹³ Å, the density functional's integration grid is not.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="3a96fae1"></a>
    <a id="notes-A7"></a>

    ### Notes for A7. How does the electron cloud respond to a field?

    **The polarizability** $\alpha$ says how easily an electric field shifts the molecule's electrons: the induced dipole is $\alpha\,\mathbf E$, a symmetric 3×3 tensor, here in Å³. PySCF's Raman calculation states it at the relaxed geometry (`equilibrium.polarizability_ang3`) — one more calculation beside the $6N$ pushed ones. Two numbers describe it whatever the molecule's orientation: its mean $\bar\alpha = \tfrac13\operatorname{tr}\alpha$, and its anisotropy

    $$
    \gamma^2 = \tfrac12\bigl[(\alpha_{xx}-\alpha_{yy})^2 + (\alpha_{yy}-\alpha_{zz})^2 + (\alpha_{zz}-\alpha_{xx})^2\bigr] + 3\bigl(\alpha_{xy}^2 + \alpha_{yz}^2 + \alpha_{zx}^2\bigr).
    $$

    **A Raman band** scatters when the mode changes the polarizability. PySCF takes the derivative $\alpha' = d\alpha/dQ$ by central differences, each atom pushed ±0.005 Å along x, y and z, projected onto each mode, and combines it by Placzek's formula into the **Raman activity** of a tumbling molecule, $S = 45\,a'^2 + 7\,\gamma'^2$ in Å⁴/amu — $a'$ and $\gamma'^2$ the mean and the anisotropy above, of $\alpha'$ (`engines/vibration.md` § 4.6). An activity is not a measured intensity: the laser's and the temperature's factors are not applied. Its marks are A6's rule's, in the Raman channel. **The tensor itself is stored** beside each activity (`polarizability_derivative_ang2_per_amu12`, Å²/amu½): every polarized Raman number — a light along one direction scattered along another, a combination of a degenerate set's members (`engines/vibration-record.md` § 6) — is computed from it, and the cell checks each activity is Placzek's invariant of it.

    **Considerations.** The basis here, def2-SVP, has no diffuse functions, so $\bar\alpha$ comes out low against methanol's measured mean polarizability, 3.29 Å³ (CRC Handbook) — printed with its ratio, not asserted. Each activity is recomputed here from the stored tensor; the test suite holds the activities themselves, within 3 %, to PySCF's polarizability at geometries pushed along each mode (`engines/vibration.md` § 4.6, *the outside check*). The mirror (A6) makes two of $\alpha$'s components zero: in the frame of the mirror plane, $\alpha$ couples no in-plane direction to the plane's normal.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="fb4e1d2a"></a>
    <a id="notes-A8"></a>

    ### Notes for A8. Follow orbital energies along a mode

    **What it is** (`engines/vibration.md` § 4.8, and `engines/vibration-record.md` § 4; science § 5.6). On a molecule computed with PySCF, the run can compute the electrons again at a few points along each mode, and keep at each:

    - the energy of every orbital in a **window** around the HOMO — the highest occupied orbital; the LUMO is the lowest empty one;
    - the total energy.

    **Where it computes** — the probe's **nodes**:

    - the Gauss–Hermite points of the mode's thermal state at the **probe temperature** $T_p$, a setting of the run (300 K here);
    - three by default, $0$ and $\pm\sqrt3\,\sigma(T_p)$, weighted $\tfrac23, \tfrac16, \tfrac16$ — the same three frames a mode's own thermal set is written at (A3), so each mode is pushed by its own spread, a soft mode further than a stiff one; five or seven on request;
    - each node costs one calculation beyond the relaxed geometry's.

    **This run's setting: every mode was probed.** On a run of your own, `m.probe` is `None` for a mode the run did not probe — skip those modes in the cell.

    **What is stored, and what is a view** (`engines/vibration-record.md` § 1). The record stores what the weights alone give: the nodes, the weights, the energies at the nodes, each orbital's average over the state $\langle\varepsilon\rangle = \sum_j w_j\varepsilon_j$, and its **shift** $\langle\varepsilon\rangle - \varepsilon_0$ — one mode's share of how the level moves at that temperature. The rest are views, computed when asked. The cell rebuilds each by these formulas, from the stored nodes and energies and the mode's pattern; what each means, and when to trust it, is science § 5.6:

    | number | from the three nodes, $Q_\pm = \pm\sqrt3\,\sigma$ |
    |---|---|
    | the slope | $(\varepsilon_+ - \varepsilon_-)/2Q_+$, Eh/(amu½·Å) |
    | the coupling $g$ | slope $\times\,Q_{\mathrm{zp}}$, Eh |
    | the Huang–Rhys factor $S$ | $(g/\hbar\omega)^2$ |
    | the even part's share | $\lvert\varepsilon_+ + \varepsilon_- - 2\varepsilon_0\rvert/\lvert\varepsilon_+ - \varepsilon_-\rvert$ |
    | the harmonicity | $(\sum_j w_jE_j - E_0)/(\tfrac12\omega^2\sigma^2)$, $\sigma^2 = \sum_j w_jQ_j^2$ — 1 for a harmonic mode |
    | the noise ratio | $\lvert\varepsilon_+ - \varepsilon_-\rvert$ over the calculation's own tolerance on the orbitals |
    | the largest move, `p.largest_move_ang` | the largest atom move at the outer nodes, $\lvert Q_+\rvert\max_A\lvert\mathbf L_A\rvert$ — the outermost move's one formula (`engines/vibration-frames.md` § 4) |

    **The marks — what the numbers do not claim.** Each orbital takes one mark or none, the first that holds; the cell writes the rule out:

    1. `degenerate` — at the relaxed geometry it lies within the noise of a neighbour;
    2. `reordered` — at some node its closest match among the relaxed orbitals is another;
    3. `noise` — its two outer sides differ by no more than the noise.

    Which of a level's numbers each mark leaves blank in the views, and why, is `engines/vibration-record.md` § 4; the record keeps the level's energies. The cell holds the views' blanks to it. A slope that is zero by symmetry is expected: the torsion is antisymmetric under the mirror (A6), so no level's energy changes to first order along it — `noise` on every orbital — while its shift, second order, is large.

    **Another temperature, after the run.** `p.at(temperature_k=T′)` weighs the same energies for the thermal state at $T'$:

    - for three nodes $w_\pm = \sigma'^2/6\sigma^2$ and $w_0 = 1 - \sigma'^2/3\sigma^2$, so the nodes lose their reach when $\sigma' > \sqrt3\,\sigma$;
    - it says the share of the new state's motion beyond the outer nodes, $\operatorname{erfc}(Q_+/\sigma'\sqrt2)$, and that three nodes are blind to the state's shape.

    **The probe suits stiff modes.** The C–O stretch is near-harmonic; the torsion's outer nodes stretch O–H past its width (A5), and its harmonicity reads far above 1.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="b5705f8e"></a>
    <a id="notes-A9"></a>

    ### Notes for A9. Change an isotope and predict the new modes

    **Why one run serves every isotope** (`science/normal-modes.md` § 3.2a). Putting another isotope on an atom — deuterium for hydrogen — changes how heavy it is and nothing else. In the Born–Oppenheimer picture every calculation here makes, the electrons, the energy and its second derivatives — **the force constants** $H$, Eₕ/bohr², the molecule's own stiffness — do not depend on the nuclei's masses. The record stores the force constants over the free atoms, so the modes at other masses are one more diagonalisation with the new masses $M'$:

    $$
    D' = M'^{-1/2}\,H\,M'^{-1/2},\qquad P'D'P'\,e' = \omega'^2 e',\qquad \mathbf L' = M'^{-1/2}e',
    $$

    $P'$ removing the whole-body motions of A1 — the same motions, built from the geometry — in the new masses' metric.

    **The call** — `v.with_masses({atom index: mass in amu})` (`engines/vibration-record.md` § 6, its manual):

    - the masses are your numbers — molbuilder keeps no table of isotopes (NIST: deuterium 2.01410177812 amu, ¹⁸O 17.99915961286, ¹³C 13.00335483507);
    - every atom not named keeps its mass, so two calls compound;
    - a frequency scale (A2) compounds with it, in either order: the modes at the new masses, each at the scale, its unscaled frequency kept beside it;
    - the answer is a vibration like the record's — every call of A2–A5 and Part B works on it — and says which masses it holds: `masses_given_amu`, `mass_source` in words (the words a frame set written from it states, B9), and the result's own kept as `result_masses_amu`;
    - it diagonalises on the axes the engine computed on, `v.engine_axis_kinds` — a molecule's here, none repeating; where one repeats, the box `v.engine_cell_ang` too.

    **What the cell checks:**

    1. at the record's own masses the stored block gives the stored modes back, on both runs — diagonalised here with numpy, A1's rank rule supplying the motions to remove, and held to the record's frequencies by the rule the reader checks them by: each mode's eigenvalue — its frequency squared, in the block's units, its sign kept — within $10^{-6}$ of the largest;
    2. CH₃OD (the hydroxyl H made deuterium) and CD₃OD (every H), the second call made on the first: each states the masses given, and its modes are the diagonalisation's at its masses, by the same rule; neither keeps the probe; the result's own masses are kept beside; and an atom given its own mass again changes nothing, the probe kept;
    3. the O–D stretch against the two-body estimate $\tilde\nu_{\mathrm{OH}}\sqrt{\mu_{\mathrm{OH}}/\mu_{\mathrm{OD}}}$, $\mu$ the reduced mass of the oxygen and its hydrogen. The estimate is exact where only those two atoms move; here the rest of the molecule takes a small share of the O–H stretch's motion, $1 - (p_{\mathrm O} + p_{\mathrm H})$ (A2's shares), and the estimate is held within that share;
    4. a frequency scale and other masses compounding, in either order: CH₃OD's modes at 0.96 of their frequencies, each unscaled frequency kept beside it;
    5. the three C–H stretches, in which the hydroxyl H takes no part, each moved by less than 0.5 cm⁻¹ at CH₃OD's masses — not zero, since they mix a little anew with their neighbours (`science/normal-modes.md` § 3.2a's figure);
    6. the Teller–Redlich product rule (below), for CH₃OD and CD₃OD;
    7. a held atom's mass enters no mode — ¹³C on the CO₂'s held carbon changes nothing;
    8. every free atom's mass multiplied by one factor divides every frequency by its square root — both CO₂ oxygens ¹⁸O, $\sqrt{15.999/17.99916}$ on every mode;
    9. a mass that is not a number, refused by name;
    10. a mode's direction at other masses: every mode of the CO₂ (as stored and with both oxygens ¹⁸O), CH₃OD and CD₃OD stated by the rule (A4), and with ¹³C on the methanol's carbon the C–O stretch stated the other way — matched to the result's by its overlap, each mode a unit vector in its own masses' metric ($\sqrt m\,\mathbf L$), its C–O change per unit $Q$ turned by that overlap's sign, then of the result's sign — the match `aligned_to` makes in one call (A14).

    **The Teller–Redlich product rule**, a closed form from the masses and the moments of inertia alone, for a free molecule:

    $$
    \prod_k \frac{\tilde\nu'_k}{\tilde\nu_k} = \prod_A\Bigl(\frac{m_A}{m'_A}\Bigr)^{3/2}\Bigl(\frac{M'}{M}\Bigr)^{3/2}\Bigl(\frac{I'_1I'_2I'_3}{I_1I_2I_3}\Bigr)^{1/2},
    $$

    - $M$ is the total mass and $I$ the principal moments;
    - it is exact only for a block that every slide and turn leaves unchanged, and a real calculation's is so only nearly: this one's six whole-body motions, left in, sit at a few cm⁻¹ instead of zero (the density functional's integration grid, the relaxation's leftover force);
    - that leak moves each mode by about the leak over its own eigenvalue, so the rule is held within $10^{-3}$ (measured 1.4·10⁻⁴).

    **What other masses do not carry:**

    - the infrared and Raman strengths and the thermochemistry stay the record's, at its own masses (`infrared_view` takes the result as run);
    - the probe, where a free atom's mass changed — its nodes were placed along the run's own modes;
    - a mode's number: modes are numbered by frequency, so a pattern's number can change — the cell prints the O–D stretch's;
    - a mode's direction: each mode is stated by A4's rule from its own components, so an isotopologue may state a motion the other way (¹³C's C–O stretch, printed) — a signed number is compared after matching by overlap, as `engines/vibration.md` § 4.5 says.

    **On the anharmonicity.** The harmonic O–D/O–H ratio sits below the measured gas-phase 2718/3681 = 0.738 — a real bond's anharmonicity, which a harmonic calculation leaves out; printed, not asserted.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="1e81fd17"></a>
    <a id="notes-A10"></a>

    ### Notes for A10. Estimate infrared strengths from atomic charges

    **Where it comes from** (`science/vibrational-optical-response.md` § 2). A SIESTA cell may hold a metal, whose dipole is not defined; the charges of its atoms are. So:

    - SIESTA's force-constant run pushes each free atom ±δ along x, y and z, and at every push writes every atom's **partial charge**;
    - it writes them by two **partitions**, two ways of dividing the electrons among the atoms: Hirshfeld's and Voronoi's;
    - molbuilder takes the free atoms' dipole about their centre of mass at the relaxed geometry, $\boldsymbol\mu_A = \sum_{a\,\text{free}} q_a\,(\mathbf r_a - \mathbf r_{\mathrm{cm}})$, at each push, its change by central differences, and projects it onto each mode by A4's one rule — read from the run, with no extra calculation;
    - beside it, the view states the charge the mode moves into or out of the free atoms, $\partial q_A/\partial Q$.

    The cell reads the charges from the data file's `partial_charges` group with `xarray` — a row per push, naming the atom it moved, the axis and the side — and rebuilds both derivatives from them, for both partitions.

    **Your atom order, and SIESTA's** (`atom_index_map`; `engines/vibration-postprocessing.md` § 8). Every row molbuilder hands back is in the order you listed the atoms, counted from 0. SIESTA ran a copy sorted with the held atoms first, so its own files count otherwise: on this CO₂ the held carbon is your atom 2 and SIESTA's atom 0. Each data file states which order its rows are in, and the charges' group carries both indices. PySCF runs your order as it is.

    **A mode's pattern, in two shapes.** `m.eigenvector_canonical_per_amu12` has a row for each free atom, in `v.free_atom_idxs`' order; `m.eigenvector_canonical_over_atoms_per_amu12` has a row for every atom, a held atom's row zero. Either works with the projection, over the rows it has.

    **Held, so along a direction.** With its carbon held, the CO₂ stands for a molecule anchored in one orientation. It does not tumble, so its strength is along the light's field $\hat{\mathbf e}$, $A(\hat{\mathbf e}) = 3\times42.2561\,(\hat{\mathbf e}\cdot\partial\boldsymbol\mu_A/\partial Q)^2$ km/mol (A6), the derivative in D/(Å·amu½) — a charge of $e$ moved 1 Å is 4.80320 D. The direction is applied after the run, each a dot product, so one run answers every direction. Each mode is marked by A6's rule at the share asked.

    **The modes, by their symmetry.** CO₂ has a centre of inversion, its carbon. The cell tells its four modes apart from their patterns:

    - the two **bends**, modes 1 and 2 — the oxygens moving across the axis;
    - the **antisymmetric stretch**, mode 3 — one C–O shortens as the other lengthens;
    - the **symmetric stretch**, mode 4 — both C–O lengthen together.

    With the carbon held the two stretches lie close: in a free CO₂ the carbon moves in the antisymmetric stretch and not in the symmetric one, which sets them far apart; held, it moves in neither, and they differ only by how one C–O's stretch pulls on the other. Only a mode antisymmetric through the centre changes the dipole, so along the molecule's axis (z) only the antisymmetric stretch absorbs, and across it (x, y) the bends.

    **The mesh breaks the symmetry slightly.** The run's 500 Ry mesh — how fine the grid is that SIESTA computes the electrons on — mixes the two stretches, by $\eta = (z_2 - z_1)/(z_1 + z_2)$ from the antisymmetric stretch's two oxygens' z components. The symmetric stretch then absorbs about $\eta^2$ of the band (within 10 %: the mixing is not the only grain of the mesh). **A partition is a choice, not a measurement**: on this CO₂, Hirshfeld's and Voronoi's charges give the antisymmetric stretch's band a factor of two apart.

    **Read from another folder of the calculation**, a view says which run it read, first in its `said`, as `vibration` does (A1): the cell asks the stage's folder `01_freq` for the same view.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="520da6ad"></a>
    <a id="notes-A11"></a>

    ### Notes for A11. Compare static Raman response with the response at a laser frequency

    **What it is** (`engines/vibration-raman.md` § 2, *Raman, presented*; `science/vibrational-optical-response.md` § 3.2, § 3.2a). With Raman on, a SIESTA vibration runs **optical calls**: one SIESTA calculation at the relaxed geometry, and two for each mode, at $\mathbf R^0 \pm \delta Q\,\mathbf L$. Each writes its absorption spectrum $\varepsilon_2(\omega)$ into `<name>.optical.nc` beside the result. `read_optical_data` reads it: each call's mode, side and push $\delta Q$, the geometry it computed at — every atom in your order — and its $\varepsilon_2$ on one grid of photon energies. The cell holds each call's geometry to $\mathbf R^0 \pm \delta Q\,\mathbf L$.

    The Raman view is composed from them when asked, at the laser you name — a new laser is a new number in a second, no calculation run:

    1. the laser's photon energy, $E = hc/\lambda$;
    2. each call's spectrum widened to the width asked (never narrower than the run's own);
    3. its real part at the laser by Kramers–Kronig, $\varepsilon_1(\omega_L) - 1 = \frac{2}{\pi}\,\mathrm P\!\int \frac{\omega'\varepsilon_2(\omega')}{\omega'^2 - \omega_L^2}\,d\omega'$;
    4. the polarizability along the light, complex, $\alpha_{\hat e\hat e} = \frac{V}{4\pi}(\varepsilon - 1)$ in Å³;
    5. its change along the mode itself, $\partial\alpha/\partial Q = [\alpha(+\delta Q) - \alpha(-\delta Q)]/2\delta Q$ — not PySCF's Cartesian derivatives projected;
    6. the **Raman strength** $R = \lvert\partial\alpha/\partial Q\rvert^2$ in Å⁴/amu, its real part's change squared plus its imaginary part's: light polarised along $\hat{\mathbf e}$ in and out, a molecule held in one orientation — related to PySCF's tumbling activity of A7, not the same number. The static one stands beside it, at zero frequency, with no verdict.

    The view is never stored in the record: nothing derived is written into the calculation. An export can keep it in a file of its own, `<name>.raman.nc`, outside the calculation (A13). The view names both files it was read from by their sha256. Each mode's verdict is A6's rule over the modes' strengths at the laser, its cut and widest gap stated.

    **On this CO₂:**

    - the centre of inversion leaves one Raman-active mode, the symmetric stretch;
    - the antisymmetric stretch reads $\eta^2$ of it — A10's mixing — under the cut, a ten-thousandth; the bends, rounding;
    - so the verdicts are the inversion's own, and **the infrared and the Raman exclude each other**: no mode is active in both;
    - at a share of a millionth the antisymmetric stretch reads active: the cut moved, the numbers did not — the share is yours to judge;
    - read from the stage's folder `01_freq`, the view is the same and says which run it read, first in its `said` (A1, A10); and what that run's view then refuses names the run first — a laser of −5 nm, which is no wavelength, refused with the run named before the reason;
    - on the test suite's CO₂, on the coarser 150 Ry mesh, the antisymmetric stretch carries 0.5 % of the band — $\eta^2 = 0.005$, a mixing $\eta$ of about 7 % — and both stretches read active in both channels (`science/vibrational-optical-response.md` § 3.2b): the mesh decides the verdict, and the view says what it found in words.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="f1c58652"></a>
    <a id="notes-A12"></a>

    ### Notes for A12. Choose the displacement for a numerical derivative

    **Two rules, the person's choice before the run.** A11's derivative is a central difference at $\pm\delta Q$, and `RAMAN_STEPS` names the two rules for $\delta Q$. Each rule — its default, its setting and its warnings — is `engines/vibration-raman.md` § 1 (*The Raman step*), and why there are two is its *Why two rules*; what the step does to the derivative is `science/vibrational-optical-response.md` § 3.2b. The cell computes both, on every mode:

    - `force_constant_step`: $\delta Q = \delta/\max_A\lvert\mathbf L_A\rvert$ — the mode's most-moving atom pushed by $\delta$, the force-constant run's own step;
    - `zero_point_fraction`, the default: $\delta Q = f\,Q_{\mathrm{zp}}$, a fraction $f$ of the mode's own zero-point amplitude — ½ by default, the CO₂ run's step. An imaginary mode has no zero-point amplitude: it takes the force-constant step, and the words name it.

    **In each mode's own zero-point amplitude** — what the figure draws. The force-constant rule pushes every mode's most-moving atom the same length, so in units of $Q_{\mathrm{zp}}$ it pushes each mode by $\delta Q_{\mathrm{fc}}/Q_{\mathrm{zp}} = \delta/u_{\mathrm{zp}}$, $u_{\mathrm{zp}}$ the mode's largest zero-point move (A2): a soft mode little, a stiff heavy one a lot. The zero-point rule pushes every mode the same share of its own. PySCF's Raman takes no such step: it pushes each atom along x, y and z instead (A7).

    **One wording, one refusal.** The step is stated in one wording wherever it is read — `raman_step_words`, the view's `step_words`. A rule that is neither, or the zero-point rule without its fraction, is refused by name, by `raman_step_q` and `raman_step_words` alike, in the same words.

    The cell holds `raman_step_q` to both closed forms on every mode of both runs — the methanol's pushed as a SIESTA run would push them — and the CO₂ view's own pushes to the rule its run took. Neither run has an imaginary mode, so the words for one are shown on a made-up case.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="d208ea47"></a>
    <a id="notes-A13"></a>

    ### Notes for A13. Export and reopen the CO₂ results

    **One export, three ways in.** The Results tab's *Export*, the `jobset export` command and a script's `export(calculation, to, *, fmt="netcdf", **asks)` write the same files, into a folder **outside** the calculation; nothing is written into it. The export itself — its one door, the asks each kind of calculation takes, what it answers and what it refuses — is `model/datafiles.md` § 5a; a vibration's own files and refusals are `engines/vibration-raman.md` § 2.

    **What a script hands it:**

    - `calculation` — the calculation's folder, or any file or folder inside it (here the run's result file, then the stage's folder `01_freq`);
    - `to` — a folder outside the calculation;
    - `fmt` — `netcdf`, the data files, or `csv`, their tables;
    - the asks, each by its name — for a vibration `laser_nm`, `broaden_ev` and `activity_share`.

    **Which run it exports — the run the path names** (`engines/vibration-raman.md` § 2; the script's door, `model/datafiles.md` § 5a):

    - a path inside a run — the run's folder, its result, a file of one of its calls — exports that run, as the Results tab exports the run it shows;
    - the calculation's folder, or a stage's folder such as `01_freq`, exports that stage's newest run, as the command does;
    - a run read that holds no result is refused, naming the run and its state — never another run's result exported in its place.

    The carried CO₂'s stage ran once, so its one run, `run-0`, is also its newest: here a path inside `run-0` and the stage's folder `01_freq` name the same run. On a calculation launched again they name different runs.

    **What a vibration's export holds:**

    - `<name>.spectra.nc`, the result's data file, and on a SIESTA run with optical calls `<name>.optical.nc` — each **copied as written**;
    - with a laser named, `<name>.raman.nc`: A11's view composed now, at the width and the share named, citing the two files it was read from by name and sha256;
    - `<name>.steps.nc`, the runs' steps, made from the runs' own output files. The carried runs keep none of those (`engines/vibration-frames.md` § 6.1), so the export holds no steps file here, and its `said` says so.

    **What it answers** — a `WrittenExport`: `path`, the folder the files lie in; `files`, each file written; `size`, their bytes; `said`, what the export holds without, one sentence for each thing left out, and first, where the path named no run, which run it read (the command prints each as a `note:` line).

    **Refused by name, nothing written:**

    - an ask no export takes — a misspelled one, the close name offered;
    - an ask another kind of calculation takes;
    - a folder inside the calculation, or a name already there;
    - a run with no result yet (above);
    - a laser for a result whose Raman is not SIESTA's optical calls — a PySCF result stores its activities, with no spectrum to take a laser to.

    **The runs' steps.** `read_steps(run folder)` reads a run's steps in your atom order, and `read_steps_data` an exported `.steps.nc`. The carried runs hold no output files to read them from (above), so the cell shows `read_steps`' refusal alone. On a run of your own, `engines/vibration-postprocessing.md` § 7 shows `read_steps` and its § 9 `read_steps_data`.

    The cell:

    1. exports the CO₂ at 633 nm from its result file, reads the view back with `read_raman_data` and holds it to the view composed now;
    2. exports it again at a millionth, from the stage's folder;
    3. holds both exports to `run-0`: each holds `run-0`'s data file as written, and each view cites `run-0`'s result and optical file by their sha256;
    4. shows the export from the stage's folder saying which run it read, and the one from the result file saying none.

    The same from a terminal, on a calculation in your own projects tree. `--bundle` is the calculation's path from the tree's top, so the command exports its stage's newest run:

    ```bash
    molbuilder jobset export --bundle P/spectrum/CO2 --format netcdf --to exported \
        --laser-nm 633 --activity-share 1e-4
    ```
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="f1c10231"></a>
    <a id="notes-A14"></a>

    ### Notes for A14. Compare modes that share a frequency

    **Why some modes share a frequency** (`engines/vibration.md` § 4.5). Where a structure is symmetric, some of its modes are one motion in several directions: the CO₂'s bend, its carbon held on the axis, is the same bend in the x–z and the y–z planes, one frequency. Any turn of such a **degenerate set** is as much its modes as the one the eigensolver returned — so each member's direction, its dipole change's direction and its polarizability change are the turn's, and only the set's own totals are not.

    **Which modes, from the structure.** molbuilder reads the sets from the structure's symmetry, never from how close the frequencies came out: every rotation or reflection that puts each atom on an atom of the same species and mass (held on held, within 0.01 Å) is an operation of the structure (the species the label the engine is handed: `Au1` and `Au2` may carry different basis sets), and two modes are one set where some operation mixes them, $|D_{kl}| = |\sum_A m_A\mathbf L_{k,\pi(A)}\cdot R\,\mathbf L_{l,A}| > 0.2$. Modes of different symmetry are never mixed; within a set of $d$ modes — at most 5 in a molecule — some operation mixes any part with the rest by at least $1/\sqrt d$ (Schur's orthogonality). A frequency tolerance would not do: SIESTA's default mesh splits a pair by up to a few cm⁻¹, more than separates two different modes.

    **The record** states the sets as a table of their own (`degenerate_sets` in the result, `/modes/degenerate_sets` in its data file): each set's modes, their mean frequency and spread — checked on read against the structure and the modes.

    **The calls:**

    - `v.degenerate_sets`, each a `DegenerateSet` (`modes`, `frequency_cm1`, `spread_cm1`); `m.degenerate_partners`;
    - `v.with_set_turned(modes, rotation)` — the vibration with a set's modes replaced by the combinations given: a $k\times k$ orthogonal matrix, or the first combination's $k$ coefficients, the rest completed. A whole vibration, as `with_masses`'s is: motion, snapshots, a photon on one combination, frames (which record the combination and read back bound to it), the bond check all work on it; `v.mode_coefficients` states every mode on the modes as diagonalised, turns compounding;
    - **a combination's strengths** are the same combination of the members': $\partial\mu/\partial Q'_j = \sum_i R_{ji}\,\partial\mu/\partial Q_i$, the polarizability's alike (A7's stored tensor on PySCF). With $c_i = \hat{\mathbf e}\cdot\partial\mu/\partial Q_i$ the first combination carries the set's whole dipole change along a light's direction $\hat{\mathbf e}$, the others none;
    - the views state each set's total (`degenerate_set_totals`) — the same in every turn — and `postprocess.degenerate_set_totals` sums any per-mode number a script holds over the sets;
    - `other.aligned_to(v)` — another calculation's modes in `v`'s order, each turned onto the mode it matches: by its sign, or a set as a whole by the best rotation, each overlap stated (`alignment`: each mode's `overlap` with the reference's mode, and `overlap_with_set` with the span of that mode's set, the same where it is in none).

    **What the cell checks:**

    1. the methanol has no set — a mirror plane alone; the CO₂'s bends are one, modes 1 and 2, as the result, its data file and `degenerate_partners` state;
    2. why, worked here without molbuilder's finder: a quarter turn about the molecule's axis carries one bend wholly onto the other, and leaves each stretch on itself;
    3. turned toward x: the first combination carries the whole of the pair's dipole change along x (A10's view), the second none; both at the set's frequency;
    4. the pair's total along x — the view's `degenerate_set_totals` — is the members' sum, whatever the turn;
    5. one oxygen made ¹⁸O keeps the axis, and the pair stays a set;
    6. A9's ¹³C methanol aligned to the result: its C–O stretch matched, turned over by its overlap's sign, its C–O change the result's sign; the stretch in no set, its overlap with its set's span its own.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="42eb1283"></a>
    <a id="notes-B1"></a>

    ### Notes for B1. Choose a response with a known average

    $X(Q) = e^{\sum_k a_k Q_k}$ over the modes the snapshots move (A3's selection), with $a_k = c_k/\sigma_k$: $c = 0.6$ on the C–O stretch, its sign the one that makes $X$ fall as the C–O bond lengthens (against A4's $s_{\mathrm{CO}}$), and $\pm 0.15$ on every other. **The 0.6 is a model's**: science § 4.3's example of a strongly lopsided response, $a\sigma = 0.6$ for a contact bond, put on the stretch the photon excites so the response is curved and lopsided along that mode — not methanol's tunnelling. Read as a tunnelling decay $e^{-2\kappa d}$ with $d$ the C–O length (science § 4.3 writes the exponential as $e^{-aQ}$; here we use $e^{+aQ}$, so $a=-2\kappa d'(0)$), it would be $2\kappa=\lvert a/d'(0)\rvert$, which the cell prints: a model's number, not a molecule's.

    Its average over each state is a closed form (science § 2b.5): a thermal mode's $e^{a^2\sigma^2/2}$; for any list of chances $p_n$ over the mode's levels, science § 2b.5's $n$-quanta row summed over science § 2e.1's list, $\sum_n p_n\,e^{\lambda^2/2}L_n(-\lambda^2)$, $\lambda = aQ_{\mathrm{zp}}$, $L_n$ the Laguerre polynomial; the molecule's, the modes moving independently, the product of each mode's own (science § 2c.1). The lists are built here with numpy from science § 2e.2's rules — a thermal start $p_n = \bar n^n/(\bar n + 1)^{n+1}$; a quantum added, $p'_n \propto n\,p_{n-1}$; a quantum removed, $p'_n \propto (n+1)\,p_{n+1}$ — not taken from the toolkit.

    Because $X(Q)\,X(-Q) = 1$, a mirrored pair's mean $\tfrac12(X(Q) + X(-Q))$ has variance $\tfrac12(\langle X^2\rangle + 1) - \langle X\rangle^2$, with $\langle X^2\rangle$ the same closed form at $2a$: the error of a paired set's average is known before a single frame is drawn.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="6aa664be"></a>
    <a id="notes-B2"></a>

    ### Notes for B2. Check what positions the sampler draws

    A mode bound to a state draws its coordinate from its own random stream, one standard normal number $z$ per draw:

    - the stream is `sampling.normal_stream((seed, mode, 0))`, keyed by the mode's number;
    - the draw is the point where the state's distribution function reaches $\Phi(z)$ (science § 2d.5) — exactly, for the bell curve and for two quanta exactly alike; the cell holds it within $10^{-9}$.

    Here the C–O stretch, thermal and with two quanta. The cell holds:

    - the draws' mean square within five of its standard errors of science § 2b.3's — $\langle Q^2\rangle = \sigma^2$ thermal and $(2n+1)Q_{\mathrm{zp}}^2$ for $n$ quanta, its error from $\langle Q^4\rangle$, $3\sigma^4$ and $3(2n^2 + 2n + 1)Q_{\mathrm{zp}}^4$;
    - each distribution's own fourth moment to science § 2b.3's, within one epsilon.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="ee441058"></a>
    <a id="notes-B3"></a>

    ### Notes for B3. Equal widths can hide different distributions

    A mode put directly in its first level, `states.level(1)`, and the thermal state of one mean quantum, `states.thermal(mean_quanta=1)`, hold the same spread, $\langle Q^2\rangle = 3Q_{\mathrm{zp}}^2$ (science § 2b.3), but not the same shape: two distributions, two Gauss rules — level 1's three frames at $0, \pm\sqrt5\,Q_{\mathrm{zp}}$ weighted 0.4, 0.3, 0.3 (science § 2b.4), the bell curve's at $0, \pm 3\,Q_{\mathrm{zp}}$ weighted $\tfrac23, \tfrac16, \tfrac16$. Of a sample at 300 K, the molecules that absorbed one photon on the C–O stretch, `states.thermal(temperature_k=300).add_quantum()`, hold $2\bar n + 1$ quanta on average and are in level 1 with chance $1/(\bar n + 1)^2$ (science § 2d.4) — on a stiff mode, nearly level 1 itself; its distribution the closed form `dist.QuantumAdded`. A detected anti-Stokes event, `.remove_quantum()`, and two events in a row, each against its list built here (science § 2e.2): at one mean quantum, means exactly 3, 2 and $\tfrac{10}{3}$. Two numbers that are one to rounding are held within one epsilon.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="cd17c63a"></a>
    <a id="notes-B4"></a>

    ### Notes for B4. Turn simultaneous mode displacements into a molecular snapshot

    **Snapshots.** `v.motion(states.thermal(temperature_k=300), modes=stiff)` binds the thermal state to every mode A3's selection keeps, and `.sample(N, seed=, antithetic=)` draws $N$ snapshots (`engines/vibration-frames.md` § 3.2):

    - each mode from its own stream;
    - every atom moved by all those modes at once, $\mathbf R_A = \mathbf R_A^0 + \sum_k Q_k\mathbf L_{k,A}$;
    - frame 0 the relaxed geometry, then the snapshots: in the arrays frames 1 to $N$, which molbuilder's sentences call *frame 2 of N + 1* onward (A3's two ways of counting).

    The set drawn first is 4000 **independent** snapshots — no mirrored pairs, seed 20261127, the modes A3 kept. Independent, because mirrored pairs repeat each square, which halves $N$ for a second moment.

    **The map** shows one snapshot's moves seen two ways, each with this methanol's mirror plane (A6) edge-on:

    - across the C–O bond, and along it, the C in front of the O;
    - every atom drawn as an open ring, atoms one behind the other labelled together;
    - the title says how much of the largest move each view shows; the rest points out of the page.

    **The covariance.** Over the snapshots each atom's displacement has the covariance $\sum_k \sigma_k^2\,\mathbf L_{k,A}\mathbf L_{k,A}^{\mathsf T}$ (science § 2d.3), held here element by element within five of its standard errors, $\sqrt{(C_{ii}C_{jj} + C_{ij}^2)/N}$.

    **The bond check on a snapshot set** (A5; `engines/vibration-frames.md` § 3.3):

    - every snapshot moves all selected modes at once, so each bond's straight-line stretch is its change less the first-order change of **every** mode moved, $\Delta r - \sum_k s_kQ_k$ — rebuilt here from the snapshots' geometries;
    - the set's line and its sentence name **its farthest snapshot**: the one whose straight-line stretch is largest against its bond's width. It speaks for the set's tail, not its typical snapshot;
    - a larger set reaches further into the tail, so the line grows with $N$ — or holds, a larger set of one seed beginning with the smaller's snapshots — while the typical snapshot stays where it was;
    - the cell prints the share of snapshots beyond a width, the farthest and the median. What they mean — and the same with the torsion in the motion — is science § 2b.6; what to make of them is yours.

    The table after draws the same motion in **mirrored pairs**, seed 20261127, at 64, 512 and 4000 snapshots — the sets science § 2b.6's table measures. Each larger set begins with the smaller's snapshots, so its farthest is at least as far. Its 4000 are another set than the 4000 independent snapshots above, so their numbers need not agree.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="5806b95c"></a>
    <a id="notes-B5"></a>

    ### Notes for B5. How many snapshots give a reliable mean?

    The response is $X(Q)=e^{\sum_k a_kQ_k}$ (B1). In this example, every selected mode is thermal except the C–O stretch, which is assigned the one-quantum-added state. Each mode keeps its own random stream, so the stretch is sampled from that state directly rather than approximated by a distribution with the same variance.

    The cell increases the number of antithetic snapshot pairs and compares each sample mean with the exact product of the modes' closed-form averages. The comparison is scaled by the sampling error known from the model. A small sample can miss the exact mean by several of its own estimated standard errors: the exponential response has a long tail, and rare large values are easy for a small sample to miss. The plotted error bar is an estimate from the sampled frames, not a guarantee that the true mean lies inside it.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="b1ce811b"></a>
    <a id="notes-B6"></a>

    ### Notes for B6. What does a mirrored pair cancel?

    With `antithetic=True` each snapshot is followed by its mirror, every $Q_k \to -Q_k$: a response odd in $Q$ cancels in every pair exactly, and `snaps.parts(values)` splits the set's spread into the pair means' (the even part's) and the half-differences' (the odd part's) — science § 5.5, whether pairs help. On $X$ itself, $X(Q)X(-Q) = 1$ for every pair, and the two parts' variances are $\tfrac12(\langle X^2\rangle + 1) - \langle X\rangle^2$ and $\tfrac12(\langle X^2\rangle - 1)$, each held within five of its own standard errors.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="affa53bb"></a>
    <a id="notes-B7"></a>

    ### Notes for B7. Compare two states using the same draws

    The random stream is keyed by mode number. With the same seed, the thermal sample and the sample with one quantum added to the C–O stretch have identical draws for every other mode; only the stretch coordinate changes (`engines/vibration-frames.md` § 3.3).

    The code subtracts the two responses frame by frame before estimating the difference of their means. This paired comparison cancels much of the variation contributed by modes that did not change. It checks the result against the difference of the closed forms and compares its estimated error with the error from two independent seeds (`science/vibrational-averaging.md` § 5.5).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="40415854"></a>
    <a id="notes-B8"></a>

    ### Notes for B8. Continue a sampling run

    The streams are drawn in blocks, so the same seed drawn further, `sample(N, seed=, start=N)`, is the next $N$ snapshots — `sample(2N)` begins with `sample(N)`.

    - Each part is written as a set of its own (`write_frame_set`, into the temporary tree's `structure/` topic) and read back.
    - The two calculations' results are then put end to end as `engines/vibration-frames.md` § 7's worked lines do: each set's values and stored weights, frame 0 left out, each set's weights scaled by its share of the whole.
    - The average and its error come from the pair means (`sampling.pair_means`, `sampling.mean_with_error`): the one set of $2N$'s, within one epsilon.

    **What the writer says beside each set** (`Written.said`):

    - its provenance: methanol's run records none of the settings it relaxed the structure with, so a transport calculation cannot cite the set (A1);
    - the bond check's line, where a snapshot passes a width, by B4's farthest-snapshot rule.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="697e0322"></a>
    <a id="notes-B9"></a>

    ### Notes for B9. Recover a saved sampling model

    `read_frame_set(path)` with no vibration given reopens the run its `vibration_run` row names — here, in the temporary tree — and binds the motion it recorded again. It is the set as written:

    - item $i$ is frame $i$, frame 0 the relaxed geometry at weight 0;
    - its weights as its file states them;
    - its frames' geometries as written (`written_positions_ang`), the same within the structure file's $10^{-6}$ Å — the plot draws them, the file's own;
    - its rows as written (`rows`, the structure's own reader's).

    A calculation's results pair with its frames by the file, so its analyses take one value per frame, frame 0 first.

    **A set at other masses** (`engines/vibration-frames.md` § 5). A set made from `v.with_masses(...)` (A9) states its masses: every atom's in the structure's `mass_amu` channel, and which are not the result's in its `mass_source` row. Read back, its vibration is brought to the set's masses before its state is bound again, so its mode is the mode at those masses — here CH₃OD's O–D stretch, its own three frames at 300 K, and snapshots of CH₃OD's stiff modes.

    **A set at a frequency scale.** A set made from `v.with_frequency_scale(f)` (A2) states its scale in a `frequency_scale` row; read back, its vibration is brought to that scale too, so its mode is the scaled mode.

    **A set of your own** (`engines/vibration-frames.md` § 3.4). The recipes are two of many; any frames — a grid over two modes to see a cross term, say — are written by the writer's second form, `write_frame_set(path, positions, weights, vibration=v, rows=..., frame_rows=...)`:

    - the geometries are yours, made by the one displacement rule, `v.displaced({k: q_k, …})` (A2);
    - the weights are yours, every frame's, summing to 1; here the product of modes 2 and 3's own three-frame rules;
    - your rows say what made them — the rule, the assumptions, each frame's coordinates — and the writer adds what every set needs: the provenance and the masses.

    Read back, it is a `FrameSet`: its geometries and weights as written.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="29590cfe"></a>
    <a id="notes-B10"></a>

    ### Notes for B10. Choose weighted positions for a single mode

    For one mode, `mode.bind(chain).frames(m)` places $m$ frames at the Gauss quadrature nodes of that state's coordinate distribution. The rule reproduces polynomial moments through degree $2m-1$ (`engines/vibration-frames.md` § 4). The notebook writes five-frame sets for the thermal and one-quantum-added states of the C–O stretch, then compares their averages with the exact response.

    For even $k$, the moments used in the check are

    $$
    \begin{aligned}
    \langle Q^k\rangle_{\rm th}
      &= \sigma^k(k-1)!!,\\
    \langle Q^k\rangle_{+1}
      &= Q_{\rm zp}^k\,\bar n'^{k/2}(k-1)!!
         \frac{\bar n+(\bar n+1)(k+1)}{\bar n'},\qquad
         \bar n'=2\bar n+1,
    \end{aligned}
    $$

    and odd moments vanish for these symmetric distributions. Five nodes reproduce moments through degree 9; the cell checks those moments and bounds the remaining error in the exponential average.

    Reweighting the thermal nodes to represent the photon-added state is possible, but it cannot create support beyond the thermal set's outermost nodes. The toolkit reports that limitation; the photon-added state's own nodes and weights perform better here. A quadrature rule is most reliable for the distribution it was built to represent.

    `outermost_move` reports the largest atomic displacement among a mode's outermost quadrature frames, a useful geometry-scale diagnostic before writing the set. The final plot compares the state densities, their quadrature nodes, and the reweighted thermal nodes.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="scientific-readings-end"></a>
    ## Scientific readings

    - **Oscillator positions.** DePrince Lab, Florida State University, [“Vibrational Motion”](https://www.chem.fsu.edu/~deprince/tutorials/jupyter_notebooks/vibration/vibration.html), *Introduction to Quantum Mechanics*. Background for the methanol tutorial.
    - **Calculated and measured frequencies (A2).** R. D. Johnson III, ed., [NIST Computational Chemistry Comparison and Benchmark Database](https://doi.org/10.18434/T47C7Z), SRD 101, release 22 (May 2022). [Frequency-scaling notes](https://cccbdb.nist.gov/vibnotesx.asp).
    - **Normal coordinates and symmetry.** E. B. Wilson, Jr., J. C. Decius and P. C. Cross, [*Molecular Vibrations: The Theory of Infrared and Raman Vibrational Spectra*](https://store.doverpublications.com/products/9780486639413). McGraw-Hill, New York, 1955. Dover edition, 1980, ISBN 978-0-486-63941-3.

    [Return to the reading guide](#student-interpretation).
    """)


if __name__ == "__main__":
    app.run()
