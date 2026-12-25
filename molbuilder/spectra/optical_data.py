"""A SIESTA VIBRATION'S OPTICAL CALLS AS STRUCTURED DATA -- ``<label>.optical.nc``
at the run's root, the record of the Raman phase so far
(`engines/vibration-siesta-run.md` § 8; every name it holds,
`model/datafiles.md` § 9.3).

MODULE  spectra.optical_data (L2; numpy, netCDF4 and the shared variable
        record; it travels beside the job, `runwrap.members`)
ROLE    :func:`write_optical_data` -- the optical calls' payload, composed by
        `spectra.siesta_vibration` from the run's index and each call's own
        files, written as the file: every variable stating itself
        (:class:`ncdata.Var`), each value copied from the payload at its
        record key (`ncdata.copy_stated`), the attributes holding a record
        by the file's list (:data:`RECORD_ATTRS`, `ncdata.json_attrs`);
        :func:`read_optical_data` -- the file back as
        the payload, which is the file's test and a person's script's
USED-BY the record step of each optical call and the run's finish
        (`spectra.siesta_vibration`); the Raman view
        (`spectra.raman`: the file read, δ's and dQ's definitions, the Raman
        step's variable and attribute for its own file, the equilibrium's
        gap its lower cuts are read against); the export
        (`spectra.export`: the file read and copied); `postprocess`
        (``read_optical_data``)

**The groups** (`model/datafiles.md`): ``/`` what the calculation is, in
words, and how it was computed -- SIESTA's version and the run -- with the
molbuilder that prepared it (§ 2b);
``/settings`` every optical keyword as the deck wrote it, the direction, the
selection as asked and as applied, ``δ``, the Raman step -- its rule and the
zero-point fraction under the second -- and the optical deck's whole text
and sha256; ``/structure`` the reference geometry -- the result's own
layout (`ncdata.write_structure_group`), its atom axis listed by
user index; ``/frames`` one row per optical call: its mode, frequency, side
and ``δQ``, the geometry it computed at, its state and the run that computed
it, its output's SCF facts -- the Fermi level per spin channel -- the
Kohn-Sham HOMO-LUMO gap per spin channel from its ``<label>.EIG``, its
``.EPSIMG`` header's, and ε₂ over ``frame × photon_energy_ev × spin``; the
spin channels the optical deck's spin computes.

**A frame not yet run is a row of fills** beside its state: the file is
rewritten after each call, so it is the Raman phase so far.  Every frame
that holds a spectrum holds it on one grid of photon energies -- the calls
share one deck -- and a frame on another grid is refused by name.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

# TWO WAYS, because this module travels beside the job.
try:                                        # inside molbuilder
    from ..atom_permutation import AtomIndexMap
    from ..ncdata import (NC_LOCK, Var, as_bytes, axis_values, checked,
                          coordinate, copy_stated, empty, in_memory, key_of,
                          json_attrs, read_variables,
                          scf_cycles_var, state, unjson_attr, unnumber_attr,
                          write_group)
    from ..persist import (FLOOR, RESULT_WRITTEN_BY, Family, FileRefused,
                           unknown_keys, write_bytes)
    from ..runfiles import ROLE_SIESTA_OUT, SIESTA_EIG, SIESTA_EPSIMG, compose
    from ..structure import Structure as _Structure
    from ..ncdata import read_structure_group, write_structure_group
    from .datafile import UNSTATED
    from .result_keys import REFUSED_WAY
    from .results import (DATED_STEP, OPTICAL_FINISHED, OPTICAL_PENDING,
                          dated_step_row)
    from ..runpoints import FAILED, LEFT_OUT, NOT_DONE, NOT_RUN
except ImportError:                         # beside a job, in mb_vibration.pyz
    from atom_permutation import AtomIndexMap  # type: ignore[no-redef]
    from ncdata import (NC_LOCK, Var, as_bytes,  # type: ignore[no-redef]
                        axis_values, checked, coordinate, copy_stated, empty,
                        key_of, in_memory, json_attrs,
                        read_variables, scf_cycles_var, state,
                        unjson_attr, unnumber_attr, write_group)
    from persist import (FLOOR,  # type: ignore[no-redef]
                         RESULT_WRITTEN_BY, Family, FileRefused,
                         unknown_keys, write_bytes)
    from runfiles import (  # type: ignore[no-redef]
        ROLE_SIESTA_OUT, SIESTA_EIG, SIESTA_EPSIMG, compose)
    from structure import Structure as _Structure  # type: ignore[no-redef]
    from ncdata import (  # type: ignore[no-redef]
        read_structure_group, write_structure_group)
    from spectra_datafile import UNSTATED  # type: ignore[no-redef]
    from result_keys import REFUSED_WAY  # type: ignore[no-redef]
    from results import (DATED_STEP,  # type: ignore[no-redef]
                         OPTICAL_FINISHED, OPTICAL_PENDING, dated_step_row)
    from runpoints import (  # type: ignore[no-redef]
        FAILED, LEFT_OUT, NOT_DONE, NOT_RUN)

#: The file's schema, stated in it (`model/datafiles.md` § 2b): every
#: version read by key (:data:`FAMILY`).
DATA_SCHEMA = "molbuilder/optical-data@6"

#: WHAT THE CALCULATION IS, in words -- the file's own title.
WHAT = ("SIESTA's optical calculation: the imaginary part of the dielectric "
        "function, eps2, for a field along the direction /settings states -- "
        "first-order perturbation over the self-consistent states, with no "
        "local field (independent states) -- at the force-constant run's "
        "reference geometry and at +dQ and -dQ along every mode planned, "
        "those of the modes off left out "
        "(engines/vibration-siesta-run.md § 8; "
        "science/vibrational-optical-response.md "
        "3)")

#: The payload's keys, and its settings' -- a key this file does not know
#: is refused by name rather than dropped; a frame's keys are its
#: variables' (:data:`FRAME`, :func:`_checked`).
_PAYLOAD_KEYS = ("label", "run", "engine", "engine_version",
                 "molbuilder_version",
                 "settings", "structure", "atom_index_map", "masses_amu",
                 "photon_energy_ev", "spin", "frames")
_SETTINGS_KEYS = ("keywords", "direction", "selection", "delta_ang",
                  "step", "deck_name", "deck_text", "deck_sha256")
#: THE ATTRIBUTES THIS FILE HOLDS AS RECORDS (`model/datafiles.md` § 2;
#: § 9.3 marks each **record**) -- ``/settings``' keywords, direction and
#: selection: the one list they are written as JSON text by
#: (`ncdata.json_attrs`) and read back by.
RECORD_ATTRS = ("keywords", "direction", "selection")
#: WHAT A FRAME'S RECORD FILLS, by the variable's name -- each at its record
#: key (`ncdata.copy_stated`); its eps2, stored by photon energy then spin
#: where the record holds it by spin then photon energy, is the writer's.
_FROM_FRAME = ("call", "mode", "frequency_cm1", "side", "dq_amu12_ang",
               "position_ang", "state", "computed_in", "scf_cycles",
               "total_energy_ev", "fermi_level_ev", "homo_lumo_gap_ev",
               "engine_elapsed_s", "f_sum", "drude_wp2_eh2")


class OpticalDataError(ValueError):
    """The payload does not lay out as this file, or the file is not one
    this molbuilder reads -- the message names the key or the schema."""


class OpticalDataUnreadable(OpticalDataError, FileRefused):
    """A ``<label>.optical.nc`` read back that is not this file, or one
    below its floor (:data:`FAMILY`): a file its reader cannot read, carrying
    the mark the two edges say (`persist.FileRefused`,
    `execution/job-contracts.md` § 6.1).  The writer's checks carry
    none."""


#: HOW A FRAME'S dQ WAS TAKEN, by the Raman step the file states -- the one
#: wording the optical file's frames and the Raman view's modes define it by
#: (`model/datafiles.md` § 9.3, § 9.4).
DQ_DEFINITION = (
    "dQ in mass-weighted coordinates by the Raman step the file states: "
    "delta / max_k |L_k| under force_constant_step -- max_k |L_k| the length "
    "of the largest atom's displacement vector, so the atom that moves most "
    "moves by delta -- and f Q_zp under zero_point_fraction, an imaginary "
    "mode delta / max_k |L_k| (engines/vibration-raman.md § 1)")

#: The settings' number, ``/settings``' variable beside the Raman step's.
_SETTINGS_VARS = (
    Var("delta_ang", (), "given", "angstrom",
        "the force-constant run's step",
        "delta, from the force-constant run's .FC header: the move the "
        "force-constant run gave each free atom; where a frame's dQ is "
        "taken by it, dq_amu12_ang's definition says"),
)
#: THE RAMAN STEP'S VARIABLE in ``/settings`` (from ``@6``), its rule the
#: attribute :data:`STEP_RULE_ATTR` beside it: the one table the writer
#: writes the step by.
RAMAN_STEP_VARS = (
    Var("zero_point_fraction", (), "given", "1",
        "the share of each mode's zero-point amplitude",
        "f under the Raman step zero_point_fraction: each mode's frames "
        "pushed by dQ = f Q_zp, Q_zp its zero-point amplitude; NaN under "
        "force_constant_step", key="step.zero_point_fraction"),
)
#: THE ATTRIBUTE THE RAMAN STEP'S RULE IS STATED BY, beside
#: :data:`RAMAN_STEP_VARS`' fraction -- in the optical calls' file and the
#: Raman view's (`spectra.raman`), both by :func:`step_attrs` and
#: :func:`step_of`.
STEP_RULE_ATTR = "step_rule"

#: WHAT THE FILE'S READER DECLARES OF IT (`execution/job-contracts.md`
#: § 6.1b), read by the one door (`ncdata.checked`): the result files'
#: floor, its version and its writer stated in its root's attributes; the
#: Raman step of a file that states no rule -- dated, the vibration
#: result's row (`spectra.results.dated_step_row`), read from version 6;
#: and each frame's HOMO-LUMO gap, a variable added at 2.110.0 with no
#: version moved, said missing in a file written before (its frames' gaps
#: not recorded).
FAMILY = Family.of(
    DATA_SCHEMA, stated_in="attrs", written_by_key=RESULT_WRITTEN_BY,
    oldest=FLOOR, oldest_way=REFUSED_WAY,
    added={("groups", "frames", "variables", "homo_lumo_gap_ev"): "2.110.0"},
    changes=(dated_step_row(("groups", "settings", "attrs", STEP_RULE_ATTR),
                            6, DATED_STEP["rule"]),))


def step_attrs(step: Mapping[str, Any]) -> Dict[str, str]:
    """The Raman step's rule as a file's attribute,
    ``{STEP_RULE_ATTR: rule}``."""
    return {STEP_RULE_ATTR: str(step["rule"])}


def step_of(attrs: Mapping[str, Any],
            zero_point_fraction: Optional[float]) -> Dict[str, Any]:
    """The Raman step back from a file -- ``{rule, zero_point_fraction}``,
    the rule from its attribute (:data:`STEP_RULE_ATTR`) as its family read
    it, the fraction as :data:`RAMAN_STEP_VARS` read it."""
    return {"rule": str(attrs[STEP_RULE_ATTR]),
            "zero_point_fraction": zero_point_fraction}


def _frame_vars(label: str) -> Tuple[Var, ...]:
    epsimg = compose(label, SIESTA_EPSIMG)
    eig = compose(label, SIESTA_EIG)
    out = f"the call's output, {label}_<stage>{ROLE_SIESTA_OUT}"
    return (
        coordinate("frame", more=(
            "the optical calls': frame 0 the force-constant run's reference "
            "geometry, then every mode's +dQ and -dQ sides, in the "
            "order the calls were planned (engines/vibration-siesta-run.md "
            "§ 3)")),
        coordinate("atom"), coordinate("xyz"),
        Var("photon_energy_ev", ("photon_energy_ev",), "coordinate", "eV",
            "the photon energy",
            "the light's energy of each row, hbar*omega, as SIESTA wrote it: "
            "Optical.Broaden / 10 apart (Src/optical.F)",
            source=epsimg),
        coordinate("spin", more="the channels the optical deck's spin "
                                "computes, in the SIESTA family's names"),
        Var("call", ("frame",), "given", "", "the call's folder",
            "its folder below the run: optical/f000, optical/f001, ...",
            dtype=str, auxiliary=True),
        Var("mode", ("frame",), "given", "1", "the mode it is displaced along",
            "the mode's 1-based index in the result; -1 at frame 0",
            dtype="i4", fill=-1),
        Var("frequency_cm1", ("frame",), "given", "cm-1",
            "the mode's frequency", "the harmonic frequency; NaN at frame 0"),
        Var("side", ("frame",), "given", "1", "the side of the displacement",
            "+1 or -1 along the mode; 0 at frame 0", dtype="i4"),
        Var("dq_amu12_ang", ("frame",), "given", "amu^1/2 angstrom",
            "the displacement along the mode",
            DQ_DEFINITION + "; NaN at frame 0"),
        Var("position_ang", ("frame", "atom", "xyz"), "raw", "angstrom",
            "the atom's position",
            "the geometry the call computed at, in the user order; NaN for a "
            "call that wrote none", source=out),
        # THE STATES IN THEIR OWN WORDS -- the file's two
        # (`results.OPTICAL_FINISHED`, `OPTICAL_PENDING`), a point's
        # (`runpoints`).
        Var("state", ("frame",), "state", "", "the call's state",
            "by the run's one done rule (engines/vibration-siesta-run.md "
            "§ 6): "
            f"{OPTICAL_FINISHED}; {NOT_DONE} -- it ran to its end and is not "
            f"done; {FAILED} -- it ran and ended with an error; {NOT_RUN} -- "
            f"its run's walk ended before starting it; {LEFT_OUT} -- its "
            f"mode was off, the run ended without picking it; "
            f"{OPTICAL_PENDING} -- "
            f"no result yet, its row the fill", dtype=str),
        Var("computed_in", ("frame",), "state", "", "the run that computed it",
            "the run's folder below the calculation -- this run's, or the "
            "one a warm launch took the call over from; empty while pending",
            dtype=str),
        scf_cycles_var(("frame",), whose="the call's SCF",
                       key="scf_iterations"),
        Var("total_energy_ev", ("frame",), "raw", "eV", "the total energy",
            "E_KS of the call's SCF", source=out),
        Var("fermi_level_ev", ("frame", "spin"), "raw", "eV",
            "the Fermi level",
            "the channel's Fermi level at the call's last SCF cycle: its own "
            "(Ef_up, Ef_dn) under Spin.Fix, else the one Ef every channel "
            "shares (Src/write_subs.F)", source=out),
        Var("homo_lumo_gap_ev", ("frame", "spin"), "derived", "eV",
            "the Kohn-Sham HOMO-LUMO gap",
            "the channel's lowest eigenvalue above its Fermi level "
            "(fermi_level_ev), over the call's k-points, less the highest "
            "below -- where the optical sum's pairs of states begin, SIESTA "
            "summing independent Kohn-Sham states; on a metal the level "
            "spacing at the Fermi level (engines/vibration-raman.md § 4, "
            "item 6); NaN "
            "where the call left no eigenvalues", source=eig),
        Var("engine_elapsed_s", ("frame",), "raw", "s",
            "the engine's wall time",
            "SIESTA, launch to exit, as the call's session log measured it",
            source="the call's session log, its benchmark line"),
        Var("f_sum", ("frame", "spin"), "raw", "1", "the f-sum rule",
            "SIESTA's Thomas-Reiche-Kuhn check: V times the integral of "
            "omega eps2(omega) over the range, over 2 pi^2 N_e -- near 1 "
            "when the interband transitions are in the range; the Drude "
            "term is left out of eps2",
            source=f"{epsimg}, its header"),
        Var("drude_wp2_eh2", ("frame", "spin"), "raw", "Eh^2",
            "the Drude plasma frequency squared",
            "the intraband term SIESTA computes beside eps2 and leaves out "
            "of it", source=f"{epsimg}, its header",
            key="drude_wp2_ha2"),
        Var("eps2", ("frame", "photon_energy_ev", "spin"), "raw", "1",
            "the imaginary part of the dielectric function",
            "for a field along /settings' direction, each transition spread "
            "as a Gaussian of Optical.Broaden (Src/optical.F); the width a "
            "person reads is composed when it is presented "
            "(engines/vibration-raman.md § 2)", source=epsimg),
    )


def _checked(payload: Mapping[str, Any]) -> None:
    for keys, block, where in (
            (_PAYLOAD_KEYS, payload, "the optical payload"),
            (_SETTINGS_KEYS, payload.get("settings") or {}, "its settings")):
        said = unknown_keys(block, keys, note=UNSTATED)
        if said:
            raise OpticalDataError(f"{where}: {said}")
    # A FRAME'S KEYS: each variable's of a frame -- its record key -- the
    # axes the frames lie on aside.
    frame_keys = [key_of(v) for v in FRAME.values() if v.kind != "coordinate"]
    for i, f in enumerate(payload.get("frames") or ()):
        said = unknown_keys(f, frame_keys, note=UNSTATED)
        if said:
            raise OpticalDataError(f"frame {i}: {said}")


def write_optical_data(payload: Mapping[str, Any], path) -> Path:
    """``payload`` -- the optical calls as `spectra.siesta_vibration` composes
    them -- written to ``path`` through the one atomic writer
    (`persist.write_bytes`); returns the path.  Refused by name: a key this
    file does not know, and a frame whose spectrum is on another grid of
    photon energies than the payload states, and a frame whose per-channel
    values are not one per spin channel the payload states."""
    _checked(payload)
    p = Path(path)
    label = str(payload["label"])
    frames = list(payload.get("frames") or ())
    grid = np.asarray(payload.get("photon_energy_ev") or (), dtype=float)
    spins = [str(s) for s in payload.get("spin") or ()]
    structure = payload["structure"]
    # THE ATOM AXIS AS ITS MAP (`model/atom-index.md` § 5), over the
    # structure's atoms as its own door counts them.
    atoms = AtomIndexMap.from_dict(
        payload["atom_index_map"],
        n_atoms=len(_Structure.from_dict(structure).elements),
        source="the optical payload's atom_index_map")
    n_atoms = atoms.n_atoms
    settings = dict(payload.get("settings") or {})
    run = str(payload.get("run") or "")
    version = str(payload.get("engine_version") or "")
    with NC_LOCK:
        ds = in_memory(p.name)
        state(ds, title=WHAT, schema=DATA_SCHEMA,
              molbuilder_version=str(payload.get("molbuilder_version") or ""),
              engine=str(payload["engine"]), engine_version=version,
              computed_in=run)
        ds.setncatts({"label": label, "run": run})
        g = ds.createGroup("settings")
        # THE RAMAN STEP: its rule an attribute (:func:`step_attrs`), its
        # fraction by its table (:data:`RAMAN_STEP_VARS`).
        g.setncatts(json_attrs({
            "keywords": settings.get("keywords") or {},
            "direction": settings.get("direction"),
            "selection": settings.get("selection"),
            **step_attrs(settings["step"]),
            "deck_name": str(settings.get("deck_name") or ""),
            "deck_text": str(settings.get("deck_text") or ""),
            "deck_sha256": str(settings.get("deck_sha256") or "")},
            RECORD_ATTRS))
        vars_ = _SETTINGS_VARS + tuple(RAMAN_STEP_VARS)
        delta = {v.name: empty(v, {}) for v in vars_}
        copy_stated(settings, vars_, (), delta)
        write_group(g, {}, vars_, delta,
                    title="what the optical calls were asked: every optical "
                          "keyword as the deck wrote it, the direction, the "
                          "selection, delta, the Raman step -- step_rule and "
                          "its zero-point fraction -- and the deck itself")
        write_structure_group(ds, structure, atoms,
                              geometry="the geometry the optical calls "
                                       "displace",
                              masses=payload.get("masses_amu"),
                              for_spectrum=True)
        g = ds.createGroup("frames")
        dims = {"frame": len(frames), "atom": atoms, "xyz": 3,
                "photon_energy_ev": int(grid.size), "spin": len(spins)}
        vars_ = _frame_vars(label)
        sizes = {**dims, "atom": n_atoms}
        values = {v.name: empty(v, sizes) for v in vars_}
        values["frame"][:] = np.arange(len(frames))
        for axis in ("atom", "xyz"):
            values[axis][:] = axis_values(axis, n_atoms)
        values["photon_energy_ev"][:] = grid
        values["spin"][:] = spins
        stated = tuple(v for v in vars_ if v.name in _FROM_FRAME)
        for k, f in enumerate(frames):
            # ONE VALUE PER SPIN CHANNEL the file states, or refused by name.
            for name in ("fermi_level_ev", "f_sum", "drude_wp2_eh2"):
                key = key_of(FRAME[name])
                if f.get(key) is not None:
                    v = np.asarray(f[key], dtype=float)
                    if v.shape != (len(spins),):
                        raise OpticalDataError(
                            f"frame {f['call']}: {key} holds {v.size} "
                            f"value(s); the file states {len(spins)} spin "
                            f"channel(s), one each")
            copy_stated(f, stated, (k,), values)
            if f.get("eps2") is not None:
                e = np.asarray(f["eps2"], dtype=float)
                if e.shape != (len(spins), grid.size):
                    raise OpticalDataError(
                        f"frame {f['call']}: a spectrum of shape {e.shape}; "
                        f"the calls share one grid -- {len(spins)} spin "
                        f"channel(s) by {grid.size} photon energies")
                values["eps2"][k] = e.T
        write_group(g, dims, vars_, values,
                    title="one row per optical call: its mode, side and "
                          "dQ, the geometry it computed at, its state, its "
                          "SCF facts and its eps2")
        data = as_bytes(ds)
    write_bytes(p, data)
    return p


def read_optical_data(path, *, data=None) -> Dict[str, Any]:
    """``<label>.optical.nc`` back as the payload it was written from, its
    engine apart (the file says it in its ``source``, in the engine table's
    words) -- the file's door (`runfiles.WRITTEN`), read by key
    (:data:`FAMILY`: another schema refused by name, one below the floor
    with its way on, `execution/job-contracts.md` § 6.1b).  A frame not run
    reads its fills as ``None``.  ``data``, the file's bytes already in
    hand, is read from memory (`ncdata.reading`)."""
    out: Dict[str, Any] = {}
    with checked(path, family=FAMILY, error=OpticalDataUnreadable,
                 data=data) as (ds, read):
        attrs = read["attrs"]
        for key in ("label", "run", "engine_version", "molbuilder_version"):
            out[key] = str(attrs.get(key, ""))
        g = ds["settings"]
        sa = read["groups"]["settings"]["attrs"]
        held = read_variables(g)
        # THE RAMAN STEP the file states, as its family read it -- its
        # fraction where the file states its variable: none under the
        # force-constant step.
        fraction = held.get(SETTINGS["zero_point_fraction"].name)
        step = step_of(sa, None if fraction is None
                       else unnumber_attr(fraction["data"]))
        out["settings"] = {
            **{k: unjson_attr(sa[k]) for k in RECORD_ATTRS},
            "delta_ang": unnumber_attr(held["delta_ang"]["data"]),
            "step": step,
            "deck_name": str(sa["deck_name"]),
            "deck_text": str(sa["deck_text"]),
            "deck_sha256": str(sa["deck_sha256"])}
        st = read_structure_group(ds["structure"],
                                  source=f"{Path(path).name}/structure")
        out["structure"] = st["structure"]
        out["atom_index_map"] = st["atoms"].to_dict()
        out["masses_amu"] = st["masses"]
        fv = read_variables(ds["frames"])
        out["photon_energy_ev"] = [float(x) for x in
                                   fv["photon_energy_ev"]["data"]]
        out["spin"] = [str(s) for s in fv["spin"]["data"]]
        frames: List[Dict[str, Any]] = []
        for k in range(int(fv["frame"]["data"].shape[0])):
            mode = int(fv["mode"]["data"][k])
            pos = np.asarray(fv["position_ang"]["data"][k], dtype=float)
            eps2 = np.asarray(fv["eps2"]["data"][k], dtype=float).T
            f_sum = np.asarray(fv["f_sum"]["data"][k], dtype=float)
            fermi = np.asarray(fv["fermi_level_ev"]["data"][k], dtype=float)
            # THE GAP, read by key: a file written before it holds none --
            # each frame's gap not recorded.
            gap = (np.asarray(fv["homo_lumo_gap_ev"]["data"][k], dtype=float)
                   if "homo_lumo_gap_ev" in fv else np.empty(0))
            drude = np.asarray(fv["drude_wp2_eh2"]["data"][k], dtype=float)
            iters = int(fv["scf_cycles"]["data"][k])
            frames.append({
                "call": str(fv["call"]["data"][k]),
                "mode": None if mode < 0 else mode,
                "frequency_cm1": unnumber_attr(fv["frequency_cm1"]["data"][k]),
                "side": int(fv["side"]["data"][k]),
                "dq_amu12_ang": unnumber_attr(fv["dq_amu12_ang"]["data"][k]),
                "position_ang": (pos.tolist() if np.isfinite(pos).all()
                                 and pos.size else None),
                "state": str(fv["state"]["data"][k]),
                "computed_in": str(fv["computed_in"]["data"][k]),
                key_of(FRAME["scf_cycles"]): None if iters < 0 else iters,
                **{name: unnumber_attr(fv[name]["data"][k])
                   for name in ("total_energy_ev", "engine_elapsed_s")},
                "fermi_level_ev": (fermi.tolist() if fermi.size
                                   and np.isfinite(fermi).all() else None),
                # EACH CHANNEL'S GAP, or None where that channel has no
                # state on one side; None whole where none was recorded.
                "homo_lumo_gap_ev": ([float(g) if np.isfinite(g) else None
                                      for g in gap]
                                     if np.isfinite(gap).any() else None),
                "f_sum": (f_sum.tolist() if f_sum.size
                          and np.isfinite(f_sum).all() else None),
                key_of(FRAME["drude_wp2_eh2"]): (
                    drude.tolist() if drude.size and np.isfinite(drude).all()
                    else None),
                "eps2": (eps2 if eps2.size and np.isfinite(eps2).all()
                         else None)})
        out["frames"] = frames
    return out


__all__ = ["DATA_SCHEMA", "FAMILY", "RECORD_ATTRS",
           "OpticalDataError", "WHAT", "write_optical_data",
           "read_optical_data"]


#: The frames' variables by name -- what the writer asks a variable's
#: record key of (`ncdata.key_of`), and the reader reads a frame's keys
#: by.
FRAME = {v.name: v for v in _frame_vars("label")}
#: The settings' variables by name -- `delta_ang` and `zero_point_fraction`
#: the Raman view's file's too.
SETTINGS = {v.name: v for v in (*_SETTINGS_VARS, *RAMAN_STEP_VARS)}


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation",
                "molbuilder.ncdata",
                "molbuilder.persist",
                "molbuilder.runfiles",
                "molbuilder.runpoints",
                "molbuilder.spectra.datafile",
                "molbuilder.spectra.result_keys",
                "molbuilder.spectra.results",
                "molbuilder.structure")
