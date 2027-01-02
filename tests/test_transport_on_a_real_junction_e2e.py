"""The transport calculation on a junction relaxed with the real SIESTA, its
whole ladder run with SIESTA, TranSIESTA and TBtrans (`engines/transport.md`
§ 1.1, § 2a.11, § 3.1; plan § 5y, run E).

THE JUNCTION is the smallest one with the parts a transport calculation is
made of, and the one whose answer is known: a perfect chain of hydrogen at
one spacing -- a half-filled band, a metal -- its two ends the electrode
blocks, nine atoms each, and the four atoms between them the device's own,
every atom held but the middle two -- listed bridge first, then the right
block, then the left, so the order TranSIESTA needs (the blocks at the ends,
`transport/sort.py`) moves every atom and every result has to come back
through the junction's order record.  A perfect single channel conducts one
quantum, G = G0 (Landauer), and its device is bulk-like up to each electrode
boundary, so its screening is complete there (`engines/transport.md`
§ 2a.13, *the lead layer count inside the device*).  One pseudopotential,
the suite's own (`tests/fixtures/psml`), and a minimal basis keep every rung
to seconds.

THE ROAD: the junction relaxed as an ordinary optimization, its template set
as a person sets it -- each value distinguishable from the catalogue's
default, and the spin unrestricted with a fixed count; then the transport
calculation described citing that run, on the CLI and through the Transport
tab's describe; its spin set restricted in its template, and three SCF
stages' own mixing weights on Task setup's stage table, as a person sets
them; the seed and both leads prepared and launched as one group; the
device's two-point self-consistent sweep launched, launched again warm
(refused: every point is done), and cold; the transmission over the device's
newest run; the record.  And the relaxation saved as a structure pair
(`molbuilder xv2xyz --from-run`); a SIESTA vibration of that pair, its
two free atoms; a frame set of three written from the vibration's highest
mode by a script through the structure's API, as the motion toolkit writes
one (frame 0 the pair, frames at +/-sqrt(3) sigma, the mode's definition
stated in full, `model/structure.md` § 2.2f); and a second transport
calculation citing the set, its two-point self-consistent sweep at every
frame: a point per frame and voltage, the record's average over the frames,
and the data file; and the same frames stating no rows -- no weight among
them -- which the Transport tab refuses to cite.

THE TRANSPORT RUNS RESTRICTED because a polarized moment that floats, as
every transport rung's does, starts each atom at its full moment, aligned
(SIESTA's `m_new_dm.F90`).  On a junction of hydrogen alone that leaves no
minority density anywhere: the GGA potential of the empty channel puts its
states near 3000 eV and the run stays fully polarized -- measured 2026-10-08,
the leads at 8 of 8 and their Fermi level at 2176 eV, the device's SCF
stalled.  A polarized junction needs its starting moments stated (plan K22).

Every expectation is the contract's, read off what the commands answered as
the runs were made and off the folders and records they left.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from molbuilder.parse.engines import siesta_grammar as _G
from molbuilder.transport.stages import TRANSPORT_STAGES
from support.machines import SLURM
from support.real_runs import (RealRun, Said, copy_of, makes_a_real_run,
                               notified, on_the_road, point_row, prepped,
                               road_at, stage_status, stopped_by_its_line,
                               taken, told, typed)
from support.tooling import expect, needs
from support.road import (TYPED, all_written, molbuilder, one_rank,
                          set_by_the_person)
from molbuilder.structure import FROZEN_FOR_SPECTRUM_LABEL, FROZEN_LABEL


#: Nine hydrogens an electrode block, one ångström apart -- a lead cell
#: longer than the minimal basis's interaction range (§ 0.3, I11) -- and four
#: more of the same chain between the blocks.  NINE, NOT EIGHT: the
#: half-filled chain's Fermi points are k = ±π/2a, and an even block folds
#: both onto one k-point of its own cell, where the lead's surface Green's
#: function is degenerate -- measured 2026-10-09 with eight, T = 0.97 at
#: E_F exactly and 0.9998 at every other energy, at 0 V only.  An odd block
#: keeps the two apart.
_SPACING = 1.0
_LEAD = 9
_WIRE = 4
_BOX = 8.0

#: THE ORDER THE JUNCTION IS LISTED IN, by each atom's place along the chain
#: (0 the lowest): the bridge, then the right block, then the left.
#: TranSIESTA's order is the chain's, so the sort moves every atom, and its
#: record is not its own inverse -- a result put back the wrong way round is
#: told apart (`model/atom-index.md` § 4).
_LISTED = (tuple(range(_LEAD, _LEAD + _WIRE))
           + tuple(range(_LEAD + _WIRE, 2 * _LEAD + _WIRE))
           + tuple(range(_LEAD)))


def _at(place: int) -> int:
    """The index, in the junction as listed, of the atom at ``place`` along
    the chain."""
    return _LISTED.index(place)


#: THE ORDER RECORD OF TRANSIESTA'S ORDER, the chain's, as every rung's deck
#: and the composed junction state it.
_CHAIN = {"key": "transport",
          "sorted_to_original": [_at(p) for p in range(len(_LISTED))],
          "original_to_sorted": list(_LISTED)}


#: What the relaxation's template is set to before it runs -- each
#: distinguishable from the catalogue's default (300 Ry / DZP / 300 K /
#: unpolarized / a mixing weight of 0.02 and a history of 8), so a value that
#: reaches the transport template was read, not defaulted
#: (`engines/transport.md` § 3.1).  The mixer is one a hydrogen chain
#: converges with quickly; the cited run's SCF settings start each transport
#: SCF stage (TD6, 2026-10-09).
RELAXED_WITH = dict(mesh_cutoff=150.0, basis_size="SZ",
                    electronic_temperature=350.0,
                    spin_treatment="unrestricted", unpaired_electrons=2,
                    mixing_weight=0.1, pulay_history=6)

#: THE VIBRATION'S ONE SETTING THE RELAXATION DID NOT USE -- its SCF history,
#: which moves no converged result -- so a frame set stamped with the
#: vibration's settings, not the relaxation's it was saved from, is told
#: apart (the 2026-10-24 measurement on AuBDTAu).
_VIBRATED_HISTORY = 7

_BIAS = (0.0, 0.2)

#: Each SCF stage's own mixing weight, set on its tab -- every one distinct
#: from the cited run's 0.1 and from each other, so a deck carrying another
#: stage's value is told apart; electrode_R sets none and runs the
#: template's, the cited run's (`engines/transport.md` § 2a.13, `engines/transport-tab.md` § 4).
_OWN_MIXING = {"seed": 0.12, "electrode_L": 0.15, "device": 0.08}

#: The frame set the second calculation cites, written by the motion toolkit's doors
#: from a real SIESTA vibration of the relaxed pair (`molbuilder frameset
#: from-mode`; `engines/vibration-frames.md` § 4, § 6): frame 0 the pair, then the
#: three-point Gauss-Hermite nodes at +/-sqrt(3) sigma, each with its weight
#: (`science/vibrational-averaging.md` § 5.1), sigma the mode's spread at the
#: temperature stated.
_NODES_SIGMA = (0.0, 3 ** 0.5, -(3 ** 0.5))
_WEIGHTS = (2 / 3, 1 / 6, 1 / 6)
_TEMPERATURE_K = 300.0
_N_FRAMES = len(_NODES_SIGMA)

#: THE SEVEN-POINT RULE, from Abramowitz & Stegun Table 25.10 (n = 7): its
#: nodes x and weights w, so each frame sits at q / sigma = sqrt(2) x with
#: weight w / sqrt(pi) (`science/vibrational-averaging.md` § 5.1) -- the
#: order the doors write them in, frame 0 and then each pair, nearest
#: first and its positive side first (`engines/vibration-frames.md` § 4).
_X7 = (0.0, 0.816287882859, -0.816287882859, 1.673551628767,
       -1.673551628767, 2.651961356835, -2.651961356835)
_W7 = (0.810264617557, 0.425607252610, 0.425607252610, 0.054515582819,
       0.054515582819, 0.000971781245, 0.000971781245)

#: hc / k_B, cm K (CODATA 2018's second radiation constant): a mode of
#: wavenumber nu holds n = 1 / (exp(nu c2 / T) - 1) quanta at T
#: (`science/vibrational-averaging.md` § 2a).
_C2_CM_K = 1.438776877

#: A mode's own set's rows as `engines/vibration-frames.md` § 5.1's table
#: states them -- ``(name, kind, unit as written, words, page unit)``, the
#: structure's and each frame's, each unit in one place
#: (`model/structure.md` § 2.2d): blank where the name carries it, ``1`` for
#: a number of none, none for a text --
#: in its order: what the Transport tab's card shows for the set the
#: fixture wrote (`engines/transport-tab.md` § 2); the doors' rule and
#: masses as `engines/vibration-frames.md` § 4 and § 5 state them.
_SET_ROWS = (("vibration_run", None), ("vibration_result_sha256", None),
             ("mass_source", None), ("assumptions", None),
             ("sampling_rule", None), ("sampling_nodes", "1"),
             ("quantum", "1"), ("mode_index_1based", "1"),
             ("frequency_cm1", None),
             ("zero_point_amplitude_amu12_ang", None),
             ("temperature_k", None), ("mean_quanta", "1"),
             ("spread_amu12_ang", None), ("max_displacement_ang", None))
_SAMPLING = {"sampling_rule": "gauss-hermite", "sampling_nodes": 3,
             "mass_source": "standard atomic weights"}
_FRAME_ROWS = (("displacement_ang", None), ("max_atom_displacement_ang", None),
               ("q_amu12_ang", None), ("node_sigma", "1"), ("weight", "1"))

#: The PDOS of a selection asked where the Results tab asks it
#: (`/api/transport/pdos`, `web/results.md` § 2.5), a row each: every atom of
#: the junction, or the ``atoms`` it names in the user order; the point ``at`` --
#: (frame index, voltage) -- whose total DOS it is, or whose ``region``'s;
#: or the words it is ``refused`` with.
_PDOS_ASKS = (
    {"name": "a frame set's point", "calc": "P/transport/F",
     "query": "frame=1&point=0.2&orbitals=all", "at": (1, 0.2)},
    # THE BRIDGE, NAMED IN THE USER ORDER: its atoms are listed first, and
    # TranSIESTA's order puts the left block there -- the answer is the
    # bridge's only through the junction's order record.
    {"name": "the bridge's atoms, named in the user order",
     "calc": "P/transport/F", "query": "frame=1&point=0.2&orbitals=all",
     "atoms": tuple(_at(p) for p in range(_LEAD, _LEAD + _WIRE)),
     "region": "bridge", "at": (1, 0.2)},
    {"name": "by orbital type, through the device run's orbital index",
     "calc": "P/transport/F", "query": "frame=2&point=0&orbitals=s",
     "at": (2, 0.0)},
    # THE FILTER ITSELF: the minimal basis holds s orbitals alone, so a p
    # selection is refused by name -- the row above passes with or without
    # the filter.
    {"name": "an orbital type the selection's basis does not hold",
     "calc": "P/transport/F", "query": "frame=1&point=0&orbitals=p",
     "refused": "the selected atoms have no p orbital"},
    {"name": "a frame set's point that names no frame",
     "calc": "P/transport/F", "query": "point=0.2",
     "refused": "name the frame (its index, 0 … 2)"},
    {"name": "one structure's point that names a frame",
     "calc": "P/transport/T", "query": "frame=0&point=0.2",
     "refused": "cites one structure"},
)

def _junction() -> dict:
    """The junction as `molbuilder describe` takes it, listed as :data:`_LISTED`:
    one chain, its ends the electrode blocks and its middle the bridge;
    every atom held but the middle two, whose neighbours on each side are
    the same; the room at the transport boundary one lead spacing (§ 6.1c,
    I12)."""
    from molbuilder.transport.sort import (REGION_BRIDGE,
                                           REGION_LEFT_ELECTRODE,
                                           REGION_RIGHT_ELECTRODE)
    n = len(_LISTED)
    labels = ([REGION_LEFT_ELECTRODE] * _LEAD + [REGION_BRIDGE] * _WIRE
              + [REGION_RIGHT_ELECTRODE] * _LEAD)
    regions: dict = {}
    for i, place in enumerate(_LISTED):
        regions.setdefault(labels[place], []).append(i)
    middle = (_LEAD + _WIRE // 2 - 1, _LEAD + _WIRE // 2)
    regions["frozen_atoms"] = [i for i, place in enumerate(_LISTED)
                               if place not in middle]
    return {"elements": ["H"] * n,
            "positions": [[_BOX / 2, _BOX / 2, place * _SPACING]
                          for place in _LISTED],
            "regions": regions,
            "cell": [_BOX, _BOX, n * _SPACING],
            "axis_kind": ["isolated", "isolated", "transport"]}


def _highest_mode(tree: Path, run: str) -> int:
    """The highest mode of vibration run ``run`` (tree-relative), as its
    result numbers it -- the result found through the one door for a
    result on the label (`runs.on_label_at`: at the root of the run in
    phases, `engines/vibration-siesta-run.md` § 2)."""
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    result = on_label_at(tree / run, ROLE_SPECTRA)
    return int(parse_spectra_json(result).modes[-1].index_1based)


def _stripped_of_rows(built):
    """The same frames stating no rows and no mass channel -- no weight
    among them, so a citation refuses them (`model/structure.md` § 2.2f) --
    derived through the structure's door (`replace`)."""
    from molbuilder.vibration_frames import MASS_CHANNEL
    return built.replace(customized=None, annotations={
        name: channel for name, channel in built.annotations.items()
        if name != MASS_CHANNEL})


#: WHAT THE DEVICE RAN, CHANGED SINCE -- each row a copy of the single
#: voltage's calculation, its device launched, a template value then changed
#: as a person changes it; its transmission prepared now and its launch asked
#: dry takes the device's run as it ran, the change said
#: (`engines/transport.md` § 6.1, *the same engine input*): a number, a
#: block -- the k-points' offset, which changes the grid's rows and nothing
#: derived from its size.
_ANOTHER_INPUT = [
    dict(name="a number", copy="mesh-changed", item="mesh_cutoff",
         value=160.0),
    dict(name="a block", copy="k-offset-changed", item="kgrid_displacement",
         value=(0.5, 0.5, 0.0)),
]


@makes_a_real_run("module", "molbuilder-siesta")
def junction(tmp_path_factory):
    """The relaxation cited and the transport calculation run on it: a
    `RealRun` of the transport calculation, with ``cite``, the relaxation's
    citation, ``cited_before`` -- the cited run's files as the relaxation
    left them -- and every answer the road gave, by step."""
    from support.road import served
    from support.road import (described, description_with_overrides,
                              group_words, structure_saved)

    # ONE GROUP, ONE JOB (`engines/stages.md` § 2): the defaults put the
    # seed and the two leads in group 1.
    seed_and_leads_stages = ("seed", "electrode_L", "electrode_R")

    def seed_and_leads(on):
        return group_words(on.bundle, *seed_and_leads_stages)
    with on_the_road(tmp_path_factory, "junction") as tree:
        # THE RELAXATION -- an ordinary optimization, one stage.
        relax = RealRun(tree=tree, bundle=described(
            tree, "P/optimization/J", structure=structure_saved(tree, _junction()),
            name="J", calculation="optimization", stage_strategy="",
            execution={"mpi_np": 1, "omp_threads": 1}))
        # ITS TEMPLATE SET AS A PERSON SETS IT, each value said to be the
        # person's (`engines/template.md` § 6.6) -- never the whole file
        # rewritten, which records every value as a default nobody chose.
        set_by_the_person(relax.bundle, RELAXED_WITH)
        prepped(relax, "prep", stages=("coarse",))
        taken(relax, "launch", "launch", "task", "--stage", "coarse",
              "--mode", "direct", "--foreground", "--yes")
        cite = "P/optimization/J/01_coarse/run-0"
        cited_before = all_written(tree / cite)

        # THE PAIR -- the finished relaxation saved as a structure pair on
        # the command line, as the Results tab's export saves it: what the
        # run declared about its atoms and what it says about itself.
        from click.testing import CliRunner
        from molbuilder import cli
        from molbuilder.runs import run_of
        pair = "P/structure/relaxed.xyz"
        r = CliRunner().invoke(cli.cli, [
            "xv2xyz", str(run_of(tree / cite).on_label(".XV")),
            str(tree / pair), "--from-run"])
        assert r.exit_code == 0, r.output

        # THE TRANSPORT CALCULATION, described on the CLI.
        # Typed, not `support.road.described`: its printed answer is tested.
        r = molbuilder("describe", "--calculation", "transport", "--engine", "siesta",
                   "--bundle", "P/transport/T",
                   "--slot", f"junction={cite}",
                   "--bias", ",".join(f"{v:g}" for v in _BIAS),
                   "--no-low-bias-approximation")
        assert r.exit_code == 0, r.output
        run = RealRun(tree=tree, bundle=tree / "P" / "transport" / "T")
        run.said["init"] = Said(r.exit_code, r.output)
        one_rank(run.bundle)
        run.template_at_init = (run.bundle / "T.template.toml").read_text()
        # THE PERSON'S CHOICE in the calculation's own template: the spin
        # restricted (the module's head says why).  The mixing weight the
        # chain converges at in tens of cycles came with the citation.
        set_by_the_person(run.bundle,
                          {"spin_treatment": "restricted"})
        # ...AND THREE SCF STAGES' OWN MIXING WEIGHTS, on Task setup's stage
        # table -- the page's door, its Save.
        client = served()
        from support.road import read_request, save_both
        s = save_both(run.bundle, description_with_overrides(
            run.bundle, {stage: {"mixing_weight": weight}
                         for stage, weight in _OWN_MIXING.items()}),
            read_request(run.bundle), client)
        assert s.status_code == 200, s.get_json()

        # ...and through the Transport tab's describe, which writes the
        # description into the folder it names (`engines/transport-tab.md`
        # § 4), and its card's read of the citation.
        run.described_at = tree / "P" / "transport" / "T2"
        run.described_at.mkdir()
        b = client.post("/api/transport/describe", json=dict(
            engine="siesta", name="T2", junction=cite, bias=[0.0],
            dest=str(run.described_at)))
        run.said["describe"] = Said(b.status_code, json.dumps(b.get_json()))
        # ...AND AGAIN, INTO THE FOLDER IT HAS JUST DESCRIBED: Describe is
        # one act, and that folder is now a calculation (`engines/transport-tab.md` § 4).
        run.described_before = all_written(run.described_at)
        b = client.post("/api/transport/describe", json=dict(
            engine="siesta", name="T2", junction=cite, bias=[0.0, 0.5],
            low_bias_approximation=True, dest=str(run.described_at)))
        run.said["describe again"] = Said(b.status_code,
                                          json.dumps(b.get_json()))
        run.described_after = all_written(run.described_at)
        # ...AND INTO THE KIND'S TOPIC ITSELF, a folder above a calculation's
        # (`job-contracts.md` § 2.5).
        run.topic = tree / "P" / "transport"
        run.topic_before = all_written(run.topic)
        b = client.post("/api/transport/describe", json=dict(
            engine="siesta", name="T3", junction=cite, bias=[0.0],
            dest=str(run.topic)))
        run.said["describe into a topic"] = Said(b.status_code,
                                                 json.dumps(b.get_json()))
        run.topic_after = all_written(run.topic)
        a = client.get(f"/api/transport/describe_attempt?path={cite}&engine=siesta")
        run.said["describe_attempt"] = Said(a.status_code,
                                            json.dumps(a.get_json()))
        # ...AND A COPY OF IT, a pseudopotential directory typed into its
        # template by hand, its seed prepared
        # (:func:`_psml_lib_typed_on_a_cited_run`).
        run.psml_lib_typed = _psml_lib_typed_on_a_cited_run(run)

        # THE REFUSAL THAT COMES AFTER A CITATION IS READ (`task.py`).
        r = molbuilder("describe", "--engine", "siesta",
                   "--calculation", "transport",
                   "--bundle", "P/transport/X",
                   "--slot", f"junction={cite}", "--bias", "0.2,0.4")
        run.said["bias not from 0"] = Said(r.exit_code, r.output)

        # THE LADDER, a group at a time, each prepared once the one before
        # it has run.
        prepped(run, "prep seed and leads", stages=seed_and_leads_stages)
        taken(run, "launch seed and leads", "launch", "task",
              *seed_and_leads(run), "--mode", "direct", "--foreground", "--yes")
        prepped(run, "prep device", stages=("device",))
        taken(run, "launch device", "launch", "task", "--stage", "device",
              "--mode", "direct", "--foreground", "--yes")
        taken(run, "status device", "status", "device")
        typed(run, "launch device again", "launch", "task", "--stage",
              "device", "--mode", "direct", "--foreground", "--yes")
        run.device_runs_after_refusal = stage_status(run.bundle,
                                                     "device").attempts
        taken(run, "launch device cold", "launch", "task", "--stage",
              "device", "--mode", "direct", "--foreground", "--yes", "--cold")
        taken(run, "status device after cold", "status", "device")
        prepped(run, "prep transmission", stages=("transmission",))
        taken(run, "launch transmission", "launch", "task", "--stage",
              "transmission", "--mode", "direct", "--foreground", "--yes")
        # ...ITS POINTS BEFORE ANY READING OF THEIR DATA FILES IS KEPT: a
        # copy of the calculation as its transmission left it, before
        # `summarize task` reads each point (`model/parse.md` § 5e).
        run.unread = copy_of(run, "unread", lambda c: None)
        taken(run, "summarize", "summarize", "task")

        run.probe = _the_decks_a_person_sets(tree, cite, client)

        # THE MODE -- a SIESTA vibration of the relaxed pair, on the road:
        # one of the bridge's middle two atoms free, the other held with
        # every atom the relaxation held -- a partial Hessian over fewer
        # atoms, every one balanced, which prep says as information
        # (`engines/vibration.md` § 2.3a) -- so its force constants displace
        # one atom, not two; the box ticked (the pair IS the relaxed
        # geometry), at the relaxation's settings but its SCF history
        # (`_VIBRATED_HISTORY`).  Its own copy of the pair, written through
        # the structure's doors; the pair stays as the relaxation saved it.
        from molbuilder.workingcopy_structure import StructureCodec
        one_free = "P/structure/relaxed-one-free.xyz"
        held_more = StructureCodec().load(tree / pair)
        held_more.set_label(FROZEN_LABEL,
                            set(held_more.label(FROZEN_LABEL))
                            | {_at(_LEAD + _WIRE // 2 - 1)})
        StructureCodec().write(held_more, tree / one_free)
        vib = RealRun(tree=tree, bundle=described(
            tree, "P/spectrum/V", structure=one_free, name="V",
            calculation="vibration",
            execution={"mpi_np": 1, "omp_threads": 1}))
        set_by_the_person(vib.bundle, {**RELAXED_WITH,
                                       "pulay_history": _VIBRATED_HISTORY,
                                       "already_relaxed": True})
        prepped(vib, "prep freq", stages=("freq",))
        taken(vib, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
        vibration = "P/spectrum/V/01_freq/run-0"

        # THE FRAME SET, written from its highest mode by the doors on
        # the command line (`engines/vibration-frames.md` § 6).
        frame_set = "P/structure/frames.xyz"
        mode = _highest_mode(tree, vibration)
        r = molbuilder("frameset", "from-mode", vibration, "--mode",
                       str(mode), "--temperature", f"{_TEMPERATURE_K:g}",
                       "--out", frame_set)
        assert r.exit_code == 0, r.output
        run.frameset_cli = r.output

        # THE SET CITED -- a second transport calculation, its
        # pseudopotentials from the library, its spin restricted as the
        # first's; the whole ladder, a point per frame and voltage.
        # Typed, not `support.road.described`: its printed answer is tested.
        r = molbuilder("describe", "--calculation", "transport", "--engine", "siesta",
                   "--bundle", "P/transport/F",
                   "--slot", f"junction={frame_set}",
                   "--psml-lib", "pseudopotential",
                   "--bias", ",".join(f"{v:g}" for v in _BIAS),
                   "--no-low-bias-approximation")
        assert r.exit_code == 0, r.output
        from_pair = RealRun(tree=tree, bundle=tree / "P" / "transport" / "F")
        from_pair.said["init"] = Said(r.exit_code, r.output)
        one_rank(from_pair.bundle)
        run.pair_template = (from_pair.bundle / "F.template.toml").read_text()
        set_by_the_person(from_pair.bundle,
                          {"spin_treatment": "restricted"})

        # A PAIR WHOSE ASSIGNED ORIGIN PUTS ATOMS OUTSIDE ITS CELL ALONG Z,
        # cited and described: its prep writes every rung as set and says
        # which atoms are outside (`engines/transport.md` § 4).
        codec = StructureCodec()
        relaxed = codec.load(tree / pair)
        outside_pair = tree / "P" / "structure" / "outside.xyz"
        lift = np.array([0.0, 0.0, 0.5 * float(relaxed.cell[2][2])])
        codec.write(relaxed.replace(engine_offset=lift, offset_by="person"),
                    outside_pair)
        outside = RealRun(tree=tree, bundle=described(
            tree, "P/transport/outside", name="outside",
            calculation="transport", structure="P/structure/outside.xyz",
            bias="0.0", execution={"mpi_np": 1, "omp_threads": 1}))
        set_by_the_person(outside.bundle, {"spin_treatment": "restricted"})
        prepped(outside, "prep outside its cell", stages=seed_and_leads_stages,
                taken=False)
        run.outside = outside
        prepped(from_pair, "prep seed and leads", stages=seed_and_leads_stages)
        taken(from_pair, "launch seed and leads", "launch", "task",
              *seed_and_leads(from_pair), "--mode", "direct", "--foreground", "--yes")
        prepped(from_pair, "prep device", stages=("device",))
        taken(from_pair, "launch device", "launch", "task", "--stage",
              "device", "--mode", "direct", "--foreground", "--yes")
        taken(from_pair, "status device", "status", "device")
        # ITS RECORD WHILE NO TRANSMISSION HAS RUN, where the Results tab
        # asks it (`engines/transport-results.md` § 11).
        run.average_waiting = client.get(
            f"/api/transport/record?path={from_pair.bundle}").get_json()
        prepped(from_pair, "prep transmission", stages=("transmission",))
        taken(from_pair, "launch transmission", "launch", "task", "--stage",
              "transmission", "--mode", "direct", "--foreground", "--yes")
        # A SELECTION'S PDOS BEFORE ANY READING IS KEPT (`web/web-api.md`,
        # `/api/transport/pdos`).
        got = client.get(f"/api/transport/pdos?path={from_pair.bundle}"
                         f"&atoms=0&frame=1&point=0.2&orbitals=all")
        run.pdos_before = (got.status_code, got.get_json())
        taken(from_pair, "summarize", "summarize", "task")

        # ONE VOLTAGE -- a device that runs once, no points: launched, then
        # again warm (its own density stands), then again --cold, which still
        # takes the inputs its first launch gathered (`job-system.md` § 5.4).
        single = RealRun(tree=tree, bundle=described(
            tree, "P/transport/S", name="S", calculation="transport",
            structure=cite, bias="0.0", psml_lib=None,
            execution={"mpi_np": 1, "omp_threads": 1}))
        set_by_the_person(single.bundle,
                          {"spin_treatment": "restricted"})
        prepped(single, "prep seed and leads", stages=seed_and_leads_stages)
        taken(single, "launch seed and leads", "launch", "task",
              *seed_and_leads(single), "--mode", "direct", "--foreground", "--yes")
        prepped(single, "prep device", stages=("device",))
        for step, extra in (("launch device", ()),
                            ("launch device again", ()),
                            ("launch device cold", ("--cold",))):
            taken(single, step, "launch", "task", "--stage", "device",
                  "--mode", "direct", "--foreground", "--yes", *extra)
        run.single = single

        # THE DEVICE TAKING ITS INPUTS ANEW (`execution/job-system.md` § 5.4):
        # a copy whose seed and leads ran again, its device launched again --
        # carrying the inputs its last run was given -- and then with
        # `--gather`, taking the new runs' files.  The runs each device run
        # took from, as its record says (`runrecord.read_gathered_from`), and
        # the newest run of each stage it gathers from.
        def gathered(c):
            from molbuilder.jobset.materialize import latest_attempt
            from molbuilder.jobset.naming import stage_home
            from molbuilder.runrecord import RunRef, read_gathered_from
            from molbuilder.task import of as task_of

            def newest(stage):
                return latest_attempt(
                    stage_home(c.bundle, task_of(c.bundle), stage).dir)

            def took():
                return {file: str(ref) for ref, file
                        in read_gathered_from(newest("device"))}
            c.took = {}
            taken(c, "launch seed and leads again", "launch", "task",
                  *seed_and_leads(c), "--mode", "direct", "--foreground",
                  "--yes")
            c.upstream_newest = {str(RunRef.at(c.bundle, newest(stage)))
                                 for stage in ("seed", "electrode_L",
                                               "electrode_R")}
            taken(c, "launch device carried", "launch", "task", "--stage",
                  "device", "--mode", "direct", "--foreground", "--yes")
            c.took["carried"] = took()
            taken(c, "launch device gathered", "launch", "task", "--stage",
                  "device", "--gather", "--mode", "direct", "--foreground",
                  "--yes")
            c.took["gathered"] = took()
        run.gathered = copy_of(single, "gathered", gathered)

        # WHAT THE DEVICE RAN, CHANGED SINCE (`_ANOTHER_INPUT`): each a
        # copy, changed as a person changes it, its transmission prepared now
        # and its launch asked dry.
        run.another = {}
        for row in _ANOTHER_INPUT:
            def changed_since(c, row=row):
                set_by_the_person(c.bundle,
                                  {row["item"]: row["value"]})
                prepped(c, "prep transmission", stages=("transmission",))
            changed = copy_of(single, row["copy"], changed_since)
            run.another[row["name"]] = typed(
                changed, "launch transmission dry", "launch", "task",
                "--stage", "transmission", "--mode", "direct", "--dry-run",
                "--yes")

        # A SWEEP SAVED AFTER THE DEVICE RAN ONCE (`web/task-setup.md` § 8):
        # a copy of the single voltage, 0 and 0.2 V self-consistent saved on
        # Task setup, its transmission prepared as a sweep and its launch
        # asked dry -- the device holds no run at 0.2 V.
        def swept_after_once(c):
            from support.road import read_request, save_both
            t = json.loads((c.bundle / "task.json").read_text())
            t["bias"] = {**t["bias"], "voltages_v": [0.0, 0.2],
                         "low_bias_approximation": False}
            c.saved = save_both(c.bundle, t, read_request(c.bundle), client)
            prepped(c, "prep transmission", stages=("transmission",))
            typed(c, "launch transmission dry", "launch", "task", "--stage",
                  "transmission", "--mode", "direct", "--dry-run", "--yes")
        run.swept_after_once = copy_of(single, "swept-after-once",
                                       swept_after_once)

        # A LAUNCHED RUNG OF POINTS AND ITS JOB REQUEST (`execution/job-
        # request.md` § 5): a copy, the device's memory cap set on its run
        # card and its group prepared again -- its runs kept, no run opened
        # -- and a copy with a voltage added, prepared again: refused, what
        # the stage computes changed.
        from support.road import read_request, write_request

        def device_runs(c):
            return " ".join(str(n) for n in
                            stage_status(c.bundle, "device").attempts)

        def request_changed(c):
            req = read_request(c.bundle)
            device = req["stages"]["device"]
            device["execution"] = {**device.get("execution", {}),
                                   "max_memory_mb": 4000}
            write_request(c.bundle, req)
            c.said["runs before"] = Said(0, device_runs(c))
            prepped(c, "prep device again", stages=("device",), taken=False)
            c.said["runs after"] = Said(0, device_runs(c))
            typed(c, "status device", "status", "device")
        run.request_changed = copy_of(run, "request-changed",
                                      request_changed)

        def point_added(c):
            # A VOLTAGE ADDED ON TASK SETUP after the device ran -- its Save,
            # the page's door -- then the device prepared again, and what an
            # extension of it says the calculation computed.
            from molbuilder.calculation import open as open_calculation
            from molbuilder.transport.reuse import Extension
            from support.road import save_both
            t = json.loads((c.bundle / "task.json").read_text())
            t["bias"]["voltages_v"] = [*t["bias"]["voltages_v"], 0.4]
            c.saved = save_both(c.bundle, t, read_request(c.bundle), client)
            c.written = json.loads((c.bundle / "task.json").read_text())
            prepped(c, "prep device again", stages=("device",), taken=False)
            c.extension_says = Extension.at(
                open_calculation(c.bundle), "P/transport/point-added"
            ).says["bias"]
        run.point_added = copy_of(run, "point-added", point_added)

        # EVERY GROUP FINISHED, THEN THE LAST GROUP'S RUN CARD CHANGED on its
        # job request, as Task setup writes it: `status` after it.
        def last_changed(c):
            req = read_request(c.bundle)
            transmission = req["stages"]["transmission"]
            transmission["execution"] = {
                **transmission.get("execution", {}), "max_memory_mb": 4000}
            write_request(c.bundle, req)
            typed(c, "status", "status")
        run.last_changed = copy_of(run, "last-changed", last_changed)

        # A TRANSMISSION STOPPED IN ITS LOOP (`model/parse.md` § 5d.5;
        # `run-reports.md` § 2.2): a copy of the single voltage, its loop
        # made long -- the most energy points the item takes, fifty times
        # the default's; its device ran at the Gamma point, so a finer
        # k-point grid is refused by TBtrans -- launched in the background;
        # once TBtrans states a share done, the jobs launched from here
        # asked (`job-system.md` § 6.0a), the run stopped with the line its
        # launch printed and let end, and the jobs asked twice more.
        from support.road import until
        from support.replay import output_lines

        def stopped_in_its_loop(c):
            set_by_the_person(c.bundle, {"transmission_n_points": 20001})
            prepped(c, "prep transmission", stages=("transmission",))
            launched = taken(c, "launch transmission", "launch", "task",
                             "--stage", "transmission", "--mode", "direct",
                             "--yes")

            def underway():
                try:
                    lines = output_lines(c.attempt("transmission"))
                except (OSError, AttributeError):
                    return False
                return any((_progress_stated(ln) or (0.0,))[0] > 0
                           for ln in lines)
            until(underway, within=600, what="its loop underway")
            c.jobs["while it runs"] = molbuilder("jobs", "status")
            stopped_by_its_line(c, "stop as its launch said", launched)
            c.jobs["after its stop"] = molbuilder("jobs", "status")
            c.jobs["again"] = molbuilder("jobs", "status")
        run.stopped = copy_of(single, "stopped-in-its-loop",
                              stopped_in_its_loop)

        # A DEVICE WALK STOPPED AFTER ITS FIRST POINT (§ 2a.11, *Launched
        # again*): a copy of the voltage list, its device launched again
        # cold in the background, stopped with the line its launch printed
        # once its 0 V point is done -- a point takes some 15 s, so the next
        # is not -- then launched again warm.
        def walk_stopped(c):
            ran = stage_status(c.bundle, "device").attempts
            launched = taken(c, "launch device cold", "launch", "task",
                             "--stage", "device", "--mode", "direct",
                             "--yes", "--cold")

            def first_point_done():
                # ITS 0 V POINT, as `jobset status` reads the new run.
                s = stage_status(c.bundle, "device")
                return s.attempts != ran and point_row(s, _BIAS[0])["done"]
            until(first_point_done, within=600, what="its first point done")
            stopped_by_its_line(c, "stop as its launch said", launched)
            # THE STOPPED RUN AS IT ENDED, as `jobset status` reads it.
            run.walk_ended = stage_status(c.bundle, "device")
            typed(c, "launch device warm", "launch", "task", "--stage",
                  "device", "--mode", "direct", "--foreground", "--yes")
        run.walk_stopped = copy_of(run, "walk-stopped", walk_stopped)

        # THE SAME FRAMES STATING NO ROWS -- no weight among them, which a
        # citation refuses (`model/structure.md` § 2.2f).
        run.unweighted = "P/structure/unweighted.xyz"
        StructureCodec().write(
            _stripped_of_rows(StructureCodec().load(tree / frame_set,
                                                    frames=True)),
            tree / run.unweighted)
        # THE SPECTRUM VIEWER'S DOOR to the same doors' set
        # (`web/spectra.md` § 4.3), asked with the paths the page sends --
        # the result's folder and the tree picker's choice, each absolute:
        # seven frames of the same mode, then the same path again, which is
        # refused, never written over -- and, first, what the dialog shows
        # at that temperature, the load door's answer for the same result.
        from molbuilder.runfiles import ROLE_SPECTRA
        from molbuilder.runs import on_label_at
        run.frameset_shown = client.post("/api/spectra/load", json={
            "path": str(on_label_at(tree / vibration, ROLE_SPECTRA)),
            "frameset_state": {"temperature_k": _TEMPERATURE_K}}).get_json()
        ask = {"path": str(on_label_at(tree / vibration, ROLE_SPECTRA)),
               "mode": mode,
               "temperature_k": _TEMPERATURE_K, "nodes": 7,
               "out": str(tree / "P" / "structure" / "frames7.xyz")}
        run.frameset_said = [
            (a.status_code, a.get_json()) for a in (
                client.post("/api/spectra/frameset", json=ask),
                client.post("/api/spectra/frameset", json=ask))]
        run.frameset_mode = mode

        # THE TRANSPORT TAB'S CARD, for each kind it cites (`engines/transport-tab.md` § 2): what
        # the describe door says each citation's frames are, and whether the
        # shared panel asks a pseudopotential directory of the person.
        run.tab_said = {}
        for kind, cited in (("run", cite), ("mode's set", frame_set),
                            ("frames stating no weight", run.unweighted)):
            d = client.get(f"/api/transport/describe_attempt?path={cited}&engine=siesta")
            s = client.get(f"/api/transport/schema?engine=siesta"
                           f"&surface=shared&junction={cited}")
            run.tab_said[kind] = (d.get_json(), s.get_json())
        # ...and Task setup's echo of the frame-set calculation (its § 3),
        # and the tab's describe of its folder, to reuse it (`engines/transport-reuse.md` § 3).
        run.folder_said = client.get(
            f"/api/task-setup/folder?dir={from_pair.bundle}").get_json()
        run.reuse_said = client.get(
            "/api/transport/describe_attempt?path=P/transport/F"
            "&engine=siesta").get_json()
        # THE PDOS OF A SELECTION, every atom of the junction, asked where
        # the Results tab asks it, a row of `_PDOS_ASKS` each.
        everyone = range(StructureCodec().load(tree / frame_set,
                                               frames=True).n_atoms)
        run.pdos_said = {}
        for ask in _PDOS_ASKS:
            atoms = ",".join(str(i) for i in ask.get("atoms", everyone))
            got = client.get(f"/api/transport/pdos?path={tree / ask['calc']}"
                             f"&atoms={atoms}&{ask['query']}")
            run.pdos_said[ask["name"]] = (got.status_code, got.get_json())
        # A RUN OF POINTS SENT TO A QUEUE IS ONE JOB (`job-system.md` § 6.0):
        # a calculation citing the same run, prepared for a named machine
        # with queues -- its device's walk, its two points' walls summed,
        # placed at prep with its fit: said over a queue shorter than the
        # sum, and its one header written for the queue it names.  Nothing
        # runs.
        run.walk = _a_walk_prepared_for_a_queue(tree, cite)
        run.vibration = vibration
        run.frame_set = frame_set
        run.cite = cite
        run.cited_before = cited_before
        run.relax = relax
        run.pair = pair
        run.from_pair = from_pair

        def back_to_before_its_launch(refusal: str):
            # THE WAY BACK A REFUSAL PRINTS, typed as printed
            # (`execution/job-request.md` § 5): the folder saved as it
            # stands, the state before the group's first launch restored --
            # which puts the calculation's own files back too.
            import shlex
            back = [shlex.split(ln.strip())[len(shlex.split(TYPED)):]
                    for ln in refusal.splitlines()
                    if ln.strip().startswith(TYPED + " checkpoint ")]
            assert [w[:2] for w in back] == [["checkpoint", "save"],
                                            ["checkpoint", "restore"]], \
                refusal
            for words in back:
                r = molbuilder(*words, input="y\n")
                assert r.exit_code == 0, r.output

        def changed_from_the_beginning(c, stage, changes):
            # WHAT A LAUNCHED STAGE COMPUTES, CHANGED in the template, as a
            # person changes it: its group's prep refused naming the way
            # back, the way back taken, the template set again, the group
            # prepared.
            set_by_the_person(c.bundle, dict(changes))
            refused = prepped(c, f"prep {stage} refused", stages=(stage,),
                              taken=False)
            assert refused.exit_code != 0, refused.output
            back_to_before_its_launch(refused.output)
            set_by_the_person(c.bundle, dict(changes))
            prepped(c, f"prep {stage}", stages=(stage,))

        # A TRANSMISSION WHOSE EVERY POINT FAILS (`run-reports.md` § 2.9): a
        # copy of the frame set, its transmission k-point grid set to 3 x 3
        # -- its device ran at the Gamma point, and TBtrans stops as it
        # starts on a grid of 3 or more along x and y (`tbt_k_grid`'s help)
        # -- prepared again from the beginning and launched; the walk goes
        # on past each point.
        def transmission_refused(c):
            changed_from_the_beginning(c, "transmission",
                                       [("tbt_k_grid", (3, 3, 1))])
            typed(c, "launch transmission", "launch", "task", "--stage",
                  "transmission", "--mode", "direct", "--foreground",
                  "--yes")
            typed(c, "status transmission", "status", "transmission")
        run.refused = copy_of(from_pair, "transmission-refused",
                              transmission_refused)

        # A DEVICE WHOSE POINTS FINISH UNCONVERGED (`engines/transport.md`
        # § 2a.9): a copy of the voltage list, the device's own SCF let
        # finish unconverged (`SCF.MustConverge` false) within two
        # iterations -- its own values on Task setup's stage table, the
        # page's Save, which writes them and says the way back for a stage
        # that has run, the way back taken and the values saved again --
        # prepared and launched: each point's run finishes, so the walk goes
        # on along its frame.
        def the_devices_own_scf(own):
            # THE DEVICE'S OWN SCF VALUES on Task setup's stage table, the
            # page's Save -- written, the way back it says for the launched
            # device taken (`web/task-setup.md` § 8: the restore brings the
            # description back, so the change is made again there) -- then
            # the device prepared and launched.
            def alter(c):
                def save():
                    saved = save_both(c.bundle, description_with_overrides(
                        c.bundle, {"device": own}), read_request(c.bundle),
                        client)
                    assert saved.status_code == 200, saved.get_json()
                    return saved.get_json()
                back_to_before_its_launch("\n".join(save()["ran"]))
                save()
                prepped(c, "prep device", stages=("device",))
                typed(c, "launch device", "launch", "task", "--stage",
                      "device", "--mode", "direct", "--foreground", "--yes")
                typed(c, "status device", "status", "device")
            return alter
        run.unconverged = copy_of(run, "device-unconverged",
                                  the_devices_own_scf(
                                      {"scf_must_converge": False,
                                       "max_scf_iter": 2}))
        # A DEVICE WHOSE FIRST VOLTAGE DOES NOT FINISH (§ 2a.9): its SCF
        # given one iteration and SIESTA's own rule, stop unconverged -- so
        # its frame's chain ends there and the walk never runs the next
        # voltage.
        run.aborted = copy_of(run, "device-aborted",
                              the_devices_own_scf({"max_scf_iter": 1}))
        # A POLE ENERGY TOO SMALL FOR THE RUN'S TEMPERATURE (§ 6.1c): the
        # device's own `negf_eq_pole_ev` at 1.5 eV -- said, written, and
        # stopped by TranSIESTA itself.
        run.few_poles = copy_of(run, "device-few-poles",
                                the_devices_own_scf({"negf_eq_pole_ev": 1.5}))
    yield run


def _said(run, step, *words):
    said = run.said[step]
    for w in words:
        assert w in said.output, f"{step}: {w!r} not in:\n{said.output}"


#: The device's wall, per point, on the walk's run card -- two points sum to
#: 80 minutes, past the short queue's hour.
_POINT_WALL = "00:40:00"


def _a_walk_prepared_for_a_queue(tree: Path, cite: str):
    """A calculation citing ``cite`` at :data:`_BIAS`, its device stating
    :data:`_POINT_WALL` a point, prepared for ``cluster`` -- this machine's
    record with a scheduler and two queues, a short one and a long one,
    copied in as a remote machine's record is (`configuration.md` § 5):
    first naming the short queue, then the long one.  What each prep said,
    and the walk's header as the second wrote it."""
    from conftest import write_machine_record
    from molbuilder.jobset.naming import stage_home
    from molbuilder.runfiles import LAUNCH_DIR, GroupNames
    from molbuilder.scheduler import Domain
    from molbuilder.scheduler.record import (machine_scope_path,
                                             read_environment)
    from molbuilder.task import of as task_of
    from support.road import described, read_request, write_request
    here = read_environment(machine_scope_path())
    # THE NAMED TARGET'S RECORD, copied here as one probed there is: this
    # machine's, entering its environments the same way, a SLURM machine.
    write_machine_record(name="cluster", scheduler=SLURM,
                         env_init=here.env_init, domains=[
        Domain(name="short", partition="cpu", qos="short",
               max_time="01:00:00", max_cores=16,
               node_types=[{"cores": 16, "nodes": 2}]),
        Domain(name="long", partition="cpu", qos="long",
               max_time="1-00:00:00", max_cores=16,
               node_types=[{"cores": 16, "nodes": 2}])])
    walk = RealRun(tree=tree, bundle=described(
        tree, "P/transport/W", name="W", calculation="transport",
        structure=cite, bias=",".join(f"{v:g}" for v in _BIAS),
        psml_lib=None, execution={"mpi_np": 1, "omp_threads": 1}))
    # THE SPIN RESTRICTED, as the calculation the module runs has it.
    set_by_the_person(walk.bundle,
                      {"spin_treatment": "restricted"})
    request = read_request(walk.bundle)
    request["allocation"] = {"time": "01:00:00", "mem": "4G"}
    device = request["stages"]["device"]
    device["execution"] = {**device.get("execution", {}),
                           "time": _POINT_WALL}
    for queue in ("short", "long"):
        request["allocation"]["domain"] = queue
        write_request(walk.bundle, request)
        prepped(walk, f"prep on {queue}", stages=("device",), target="cluster",
                taken=False)
    task = task_of(walk.bundle)
    home = stage_home(walk.bundle, task, "device")
    names = home.names
    header = (home.dir / LAUNCH_DIR
              / GroupNames.of_points(names.stem).header)
    walk.header = header.read_text() if header.is_file() else None
    # ...and the headers anywhere else below the stage: a point's own,
    # beside its deck, or a run's copy of one.
    walk.point_headers = sorted(
        str(h.relative_to(home.dir))
        for h in home.dir.rglob(names.header))
    return walk


def _record(run):
    """The calculation's transport record, through its parser."""
    from molbuilder.parse.sidecars.transport import TransportRecordFileParser
    from molbuilder.transport.record import record_path
    from molbuilder.task import of as task_of
    task = task_of(run.bundle)
    return TransportRecordFileParser.parse(
        record_path(run.bundle, task.label)).payload


# --------------------------------------------------------------------- #
#  The citation (`engines/transport.md` § 3.1)                           #
# --------------------------------------------------------------------- #

def test_a_finished_relaxation_composes_and_says_how_it_ended(junction):
    """§ 3.1, *What is said about how it ended*: the citation is a relaxation
    run of molbuilder's own that finished; the composed copy the
    calculation recorded at its prep carries the run's conclusion line and
    what its output says it converged -- *geometry yes*, the status verb's
    words -- and its leads are the labelled blocks."""
    from molbuilder.transport.compose import load_compose_record
    record = load_compose_record(junction.bundle, citation=junction.cite,
                                 tree_root=junction.tree)
    assert record is not None
    said = record.provenance
    assert said["evidence"].startswith("rc=0 at "), said
    assert said["relaxation"]["converged"] == "geometry yes", said
    # ...and the record serves the verdict as data beside the words, which
    # the report decides on (`_run_ending.verdict_read`; until 2.69.19 the
    # page read the words).
    from molbuilder.calculation import open as open_calculation
    from molbuilder.transport.record import collect_record
    served = collect_record(open_calculation(junction.bundle),
                            partial=True)["provenance"]["slot"]
    assert served["relaxation"]["converged_ok"] is True, served
    assert said["relaxation"]["exit_code"] == 0, said
    assert len(record.electrode_left.elements) == _LEAD
    assert said["swap_electrodes"] is False


def test_a_transport_stages_run_is_not_cited(junction):
    """A transport stage's run cited as a junction must be refused as not an
    optimization's run, its kind named -- or its self-consistent field is
    judged as a relaxation that relaxed no geometry (`engines/transport.md`
    § 3.1).  This calculation's own seed rung's run."""
    from molbuilder.transport.compose import ComposeError, classify_citation
    with pytest.raises(ComposeError) as got:
        classify_citation(junction.attempt("seed"))
    said = " ".join(str(got.value).split())
    assert "is not an optimization's run" in said, said
    assert "a folder of a transport calculation" in said, said
    assert "relaxed no geometry" not in said, said


def test_a_junction_outside_its_cell_is_prepared_and_said(junction):
    """`engines/transport.md` § 4 (the user, 2026-12-04: "make sure that the
    current validation, check-in, etc., they're all advisory"): a cited pair
    whose assigned origin leaves atoms outside the cell along z is prepared
    as set, prep naming the atoms outside and TranSIESTA's own stop.  THE
    SILENT FAILURE: a prep refused for a box the person set."""
    said = junction.outside.said["prep outside its cell"]
    assert said.exit_code == 0, said.output
    lines = [ln for ln in said.output.splitlines()
             if "[cell.atoms_outside]" in ln]
    assert lines and "TranSIESTA stops when a lead atom" in lines[0], \
        said.output


def test_the_rename_is_the_calculations_own_copy_and_the_cited_run_untouched(
        junction):
    """`transport.md` § 4: the electrode rename is applied to the
    calculation's own copy of the junction; the cited run's files are read,
    never written -- by every rung run on it, too."""
    from molbuilder.transport.compose import compose_junction
    from molbuilder.transport.sort import (REGION_LEFT_ELECTRODE,
                                           REGION_RIGHT_ELECTRODE)
    out = compose_junction(junction.cite, tree_root=junction.tree,
                           engine="siesta", swap_electrodes=True)
    regions = out.junction.labels()
    zs = np.asarray(out.junction.positions)[:, 2]
    assert min(zs[regions[REGION_LEFT_ELECTRODE]]) > max(
        zs[regions[REGION_RIGHT_ELECTRODE]])
    assert out.provenance["swap_electrodes"] is True
    assert all_written(junction.tree / junction.cite) == \
        junction.cited_before


def test_a_cited_run_brings_its_settings_and_its_spin_on_both_roads(junction):
    """The cited run's deck DEFAULTS the shared settings into this
    calculation's own template, on the CLI and on the tab alike; its spin
    treatment arrives written, and a fixed count does not -- TranSIESTA
    cannot hold one -- so it is left blank and floats.  And its SCF mixer
    starts every transport SCF stage, said to be the cited run's (TD6,
    `engines/transport.md` § 3.1)."""
    from molbuilder.template import one, read_template
    describe = json.loads(junction.said["describe"].output)
    assert junction.said["describe"].exit_code == 200, describe
    written = next(n for n in describe["written"]
                   if n.endswith(".template.toml"))
    for tmpl in (read_template(junction.template_at_init),
                 read_template((junction.described_at / written)
                               .read_text())):
        assert one(tmpl, "mesh_cutoff").value == 150.0
        assert one(tmpl, "basis_size").value == "SZ"
        assert one(tmpl, "electronic_temperature").value == 350.0
        assert one(tmpl, "spin_treatment").value == "unrestricted"
        assert one(tmpl, "unpaired_electrons").value is None
        for name, value in (("mixing_weight", 0.1), ("pulay_history", 6)):
            assert one(tmpl, name).value == value, name
            assert one(tmpl, name).source == "cited", name


def _described_as_printed(said) -> tuple:
    """What `molbuilder describe` answered, as it printed it: its headline,
    the files it names as written -- the indented lines under the headline
    -- and the first command it offers, the prep."""
    lines = said.output.splitlines()
    at = next(i for i, ln in enumerate(lines) if ln.startswith("Described "))
    files = []
    for ln in lines[at + 1:]:
        if not ln.startswith("  "):
            break
        files.append(ln.strip())
    first = next(ln.strip() for ln in lines[at + 1:]
                 if ln.strip().startswith(f"{TYPED} jobset prep task"))
    return lines[at], files, first


def test_describe_from_a_citation_writes_the_description_alone(junction):
    """`execution/job-system.md` § 5.1: *`molbuilder describe` writes the
    description -- the template, `task.json`, `job-request.json`*; a
    transport calculation's junction is its first prep's
    (`engines/transport.md` § 1.1, *The first prep*: *"The transport
    calculation cites the finished relaxation, and its first prep composes
    it"*), and a pair's pseudopotentials are *copied into the calculation
    by prep* (§ 3.1).  So a describe from a cited run and from a cited pair
    -- the kind's one describe, `transport.describe` (2.65.3) -- names those
    three files as written and no other; heads its answer with the
    calculation and what it cites (§ 3's table: *the junction citation*);
    and offers the first prep naming the calculation by its address from
    the projects root (`job-system.md` § 5.3, *What molbuilder prints, you
    can type*).  The Transport tab's Describe answers the same three files
    (`engines/transport-tab.md` § 4: it *writes the template, `task.json` and `job-request.json`,
    every file or none*).  THE SILENT FAILURES: a describe that composes the
    junction or copies a file before any prep -- a record no prep checked
    against its citation -- and a next step naming no calculation, which
    acts on whatever folder it is pasted in."""
    for said, name, cited in (
            (junction.said["init"], "T", junction.cite),
            (junction.from_pair.said["init"], "F", junction.frame_set)):
        assert said.exit_code == 0, said.output
        head, files, first = _described_as_printed(said)
        assert head.startswith(f"Described transport calculation '{name}' "
                               ) and cited in head, head
        assert sorted(files) == sorted([f"{name}.template.toml", "task.json",
                                        "job-request.json"]), said.output
        assert first.endswith(f" --bundle P/transport/{name}"), first
    tab = json.loads(junction.said["describe"].output)
    assert sorted(tab["written"]) == sorted([
        f"{tab['label']}.template.toml", "task.json", "job-request.json"]), tab


def _picked_in_the_tree(page, opener: str, tree, cite) -> str:
    """The Transport tab's tree picker, opened by its button ``opener`` --
    *Choose junction…*, *Choose a frame set…* -- walked to ``cite``, a path
    from the projects ``tree``'s root, by its rows: the picked one's line,
    once the describe door answered it, returned, the dialog left open on
    *Cite this*."""
    parts = Path(cite).parts
    page.locator(opener).click()
    dialog = page.locator("dialog.molbuilder-tree-picker-dialog")
    for depth in range(1, len(parts)):
        folder = tree.joinpath(*parts[:depth])
        dialog.locator(f'li.tp-node[data-path="{folder}"]'
                       " > .tp-row > .tp-twisty").click()
    dialog.locator(f'li.tp-node[data-path="{tree / cite}"]'
                   " > .tp-row").click()
    meta = dialog.locator(".tp-meta")
    expect(meta).not_to_have_text("")
    expect(meta).not_to_have_text("Reading…", timeout=60000)
    return meta.inner_text()


def _cited_on_the_tab(page, base, junction, cite=None) -> dict:
    """The Transport tab citing the relaxation -- or ``cite``, a path from
    the tree's root -- as a person cites it: *Choose junction…*, the tree
    walked to it, *Cite this* (:func:`_picked_in_the_tree`) -- and what the
    describe door answered the page for the citation."""
    cite = cite or junction.cite
    page.goto(f"{base}/transport-calculation",
              wait_until="domcontentloaded")
    _picked_in_the_tree(page, "#transport-junction-btn",
                        junction.tree.resolve(), cite)
    dialog = page.locator("dialog.molbuilder-tree-picker-dialog")
    with page.expect_response(
            lambda r: "/api/transport/describe_attempt" in r.url,
            timeout=60000) as described:
        dialog.get_by_role("button", name="Cite this").click()
    answer = described.value.json()
    expect(page.locator("#transport-junction-readout")).to_have_text(
        answer["citation"], timeout=15000)
    return answer


def test_the_form_draws_its_rungs_and_choosing_a_junction_cites_the_run(
        junction, page, monkeypatch):
    """The one thing a transport calculation cannot go without
    (`engines/transport.md` § 3.1), as a person gives it: *Choose junction…*
    walks the tree, the picked run's line answers before it is confirmed, and
    confirmed the tab says the citation.  The form draws a tab per rung from the
    start (`engines/transport-tab.md` § 4), so that is read before the citation.

    THE SILENT FAILURE: a control renamed in the page, so the button does
    nothing when clicked and the form has nowhere to draw, with no error
    anywhere."""
    from conftest import point_the_one_door_at
    from support.live_server import serve
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    tree = junction.tree.resolve()
    parts = Path(junction.cite).parts
    with serve() as base:
        page.goto(f"{base}/transport-calculation",
                  wait_until="domcontentloaded")
        page.locator(f'.ps-entry[data-path="{tree / parts[0]}"]').wait_for(
            state="visible", timeout=20000)
        form = page.locator("#transport-form-container")
        tabs = form.locator("#transport-rung-tabs .tab-btn")
        expect(tabs).to_have_count(len(TRANSPORT_STAGES), timeout=15000)
        assert [tab.get_attribute("data-tab") for tab in tabs.all()] == list(
            TRANSPORT_STAGES)
        expect(form.locator(".tab-panel:not([hidden]) .param-grid")).not_to_be_empty()
        _picked_in_the_tree(page, "#transport-junction-btn", tree,
                            junction.cite)
        page.locator("dialog.molbuilder-tree-picker-dialog").get_by_role(
            "button", name="Cite this").click()

        expect(page.locator("#transport-junction-readout")).to_have_text(
            junction.cite, timeout=15000)


def test_the_tabs_chemistry_card_answers_for_the_cited_run(junction, page,
                                                           monkeypatch):
    """The Transport tab's chemistry card, on the relaxation it cites
    (`science/chemistry-correctness.md` § 2.5, § 2a.1a): the charge 0 by
    rule; the spin the cited run's -- unrestricted (ES7) -- its count
    floating, since a transport rung cannot hold a fixed one (ES6); and
    stating restricted on the shared panel moves the card to a closed
    shell.  Cited as a person cites it (:func:`_cited_on_the_tab`).

    MUTATION THIS MUST FAIL AGAINST: the card asked without the panel's
    spin (the analyze door dropping it) -- stating restricted leaves the
    card where the cited run's record put it."""
    from conftest import point_the_one_door_at
    from support.live_server import serve
    from support.chemistry_card import card_answered, card_blocks
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    with serve() as base:
        _cited_on_the_tab(page, base, junction)
        card_answered(page, "SIESTA")
        blocks = card_blocks(page)
        assert list(blocks) == ["SIESTA"], "transport runs on SIESTA alone"
        card = blocks["SIESTA"]
        assert "0 — rule: a transport junction is neutral" in card, card
        assert "unrestricted, moment free" in card, card

        page.select_option("#t-spin-treatment", "restricted")
        card_answered(page, "closed shell")
        card = card_blocks(page)["SIESTA"]
        assert "closed shell" in card, card


def test_the_tab_shows_what_the_citation_measured(junction, page,
                                                  monkeypatch):
    """Every finding the describe door answers the Transport tab for the
    junction it cites -- each lead's measurements among them -- is drawn on
    the tab, a row each, by the one renderer (`science/validation.md`
    § 4.1 R2, R2a, R3; `web/ui-contract.md` § 5.1).

    THE SILENT FAILURE: the tab's script finds no renderer on the page -- it
    reads it off a global that only a separate entry point publishes -- and
    draws nothing, so what the composition measured never reaches the
    person who cited the junction.

    MUTATIONS THIS MUST FAIL AGAINST: the page without the renderer's
    global entry point; a finding drawn twice."""
    from conftest import point_the_one_door_at
    from support.findings import assert_every_finding_drawn
    from support.live_server import serve
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    with serve() as base:
        said = _cited_on_the_tab(page, base, junction)["findings"]
        assert said, "the describe door measured nothing on the junction"
        assert_every_finding_drawn(page, ["#transport-junction-findings"],
                                   said)


@pytest.mark.parametrize("cited, says", [
    ("run", "Values from the run you cited"),
    ("pair", "Values from the record of the optimization your structure "
             "pair carries"),
])
def test_the_shared_panel_says_which_kind_of_citation_its_values_came_from(
        junction, page, monkeypatch, cited, says):
    """`engines/transport.md` § 3.1, `engines/transport-tab.md` § 2: the shared panel is drawn
    holding the citation's answers, and the line above it says where they
    came from -- the run cited, or the record the cited pair carries -- the
    citation's kind as the server sends it and the page reads it.  A cited
    set is drawn by the one frame-set card (`engines/transport-tab.md` § 2): its rows as the set
    stores them, none interpreted.

    THE SILENT FAILURE: the kind spelled one way by the server and another
    by the page, so the panel says the citation answered nothing while it
    holds every value it answered; a transport page saying what made the
    frames."""
    from conftest import point_the_one_door_at
    from support.live_server import serve
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    with serve() as base:
        _cited_on_the_tab(page, base, junction,
                          junction.cite if cited == "run"
                          else junction.frame_set)
        expect(page.locator("#transport-shared-source")).to_contain_text(
            says, timeout=15000)
        if cited != "run":
            _the_card_says_the_set(page.locator("#transport-junction-frameset"),
                                   junction)


def _the_card_says_the_set(card, junction):
    """The frame-set card as a person reads it for the set the fixture wrote
    (`engines/transport-tab.md` § 2; the user, 2026-11-26: "the frame's own
    information is its own, transport does not interpret that at all"): its
    count, each row by the name, value and unit the set stores -- its
    vibration run a value like any other -- and nothing transport says of
    the set: no row in other words, no note drawn, no word of what the set
    is or where it came from.  THE SILENT FAILURE: a transport page telling
    a person how the frames were made."""
    from molbuilder.vibration_frames import ROWS
    expect(card).to_contain_text(f"{_N_FRAMES} frames", timeout=15000)
    text = card.inner_text()
    cells = [c.strip() for c in card.locator(".frameset-rows td")
             .all_inner_texts()]
    stored = dict(zip(cells[0::3], cells[1::3]))
    assert stored["vibration_run"] == junction.vibration, stored
    assert stored["temperature_k"] == "300", stored
    assert stored["sampling_rule"] == "gauss-hermite", stored
    assert [n for n, _ in _SET_ROWS] == cells[0::3], cells
    # ...EACH FRAME'S ROWS UNDER THEIR STORED NAMES, a unit beside one only
    # where the set states one other than the dimensionless 1.
    heads = [h.strip() for h in card.locator(".frameset-table th")
             .all_inner_texts()]
    assert heads == ["Frame"] + [n if u in (None, "1") else f"{n} ({u})"
                                 for n, u in _FRAME_ROWS], heads
    # ...NOTHING OF TRANSPORT'S OWN about the set (`engines/transport-tab.md` § 2): its one line
    # the count -- no line saying what it is or where it came from -- and
    # no row's meaning, the notes its maker wrote staying in its file.
    lines = [x.strip() for x in card.locator(".frameset-line")
             .all_inner_texts()]
    assert lines == [f"{_N_FRAMES} frames"], lines
    for r in ROWS:
        assert r.means not in text and r.means not in card.inner_html(), \
            r.name


def test_describe_is_one_act_and_refuses_a_described_folder(junction):
    """`engines/transport-tab.md` § 4: the describe door writes a
    description into a folder that holds none and refuses one that holds one
    -- the one-calculation-per-folder refusal `molbuilder describe` asks, in the door
    that writes -- leaving the folder exactly as it was.  Without it a second
    Describe silently replaces a calculation Task setup has since changed:
    its rungs' values, its run settings."""
    said = junction.said["describe again"]
    assert said.exit_code == 409, said.output
    assert "one calculation per folder" in json.loads(said.output)["error"]
    assert junction.described_after == junction.described_before


def test_describe_refuses_a_folder_above_a_calculations(junction):
    """`job-contracts.md` § 2.5, `web/task-setup.md` § 2: a calculation sits
    at the bottom of project / topic / its folder -- a topic is not a
    destination.  Describe into the kind's own topic is refused in the
    words every door that describes says it in (`describe.refuse_place`,
    which Build's hand-over and `molbuilder describe` ask too), the topic
    left as it was.  THE SILENT FAILURE: the description written into the topic,
    every later transport calculation of the project sitting inside it.
    MUTATION THIS MUST FAIL AGAINST: the door asking no depth."""
    from molbuilder.projects import address, find_projects_root
    said = junction.said["describe into a topic"]
    assert said.exit_code == 400, said.output
    error = json.loads(said.output)["error"]
    # REFUSED, NAMING IT (`job-contracts.md` § 2.5): the topic by its
    # address in the tree.
    named = address(junction.topic, find_projects_root(junction.topic))
    assert named in error and "under a topic" in error, (named, error)
    assert junction.topic_after == junction.topic_before


def _psml_lib_typed_on_a_cited_run(junction) -> RealRun:
    """The calculation the Transport tab described on the cited run, copied
    (`support.real_runs.copy_of`), a pseudopotential directory typed into
    its template by hand -- which `describe` refuses for a cited run, and
    the template does not stop -- and its seed prepared: made by the
    module's fixture, on the road it set up."""

    def typed_and_prepared(copy):
        one_rank(copy.bundle)
        set_by_the_person(copy.bundle, {"psml_lib": "pseudopotential"})
        prepped(copy, "prep seed", stages=("seed",))
    return copy_of(RealRun(tree=junction.tree, bundle=junction.described_at),
                   "psml-lib-typed", typed_and_prepared)


@pytest.mark.parametrize("cited, says", [
    ("run", "travel with the CITED run"),
    # ...NAMING THE COMMAND THE DIRECTORY IS GIVEN BY, as typed
    # (`job-system.md` § 5.3: what molbuilder prints, you can type).
    ("pair", "copies this calculation's .psml files from pseudopotential "
             f"-- the template's `psml_lib`, named by `{TYPED} describe "
             f"--psml-lib DIR` for a cited structure pair"),
])
def test_the_seed_says_where_its_pseudopotentials_came_from_as_prep_took_them(
        junction, cited, says):
    """`engines/transport.md` § 3.1: a cited run's pseudopotentials travel
    with it and a cited pair's come from the directory the person names, and
    the seed deck's note names the one prep took them from -- by the
    citation's kind, as prep takes them.

    THE SILENT FAILURE: the note asked the template's `psml_lib` instead, so
    a directory typed by hand on a cited run had the seed say its files came
    from that directory while prep copied the run's."""
    from support.road import stage_file
    bundle = (junction.psml_lib_typed.bundle if cited == "run"
              else junction.from_pair.bundle)
    deck = stage_file(bundle, "seed", ".fdf").read_text()
    words = " ".join(line.lstrip("#").strip() for line in deck.splitlines()
                     if line.startswith("#"))
    assert says in words, words


def test_a_pair_saved_from_the_run_defaults_the_template_as_the_run_does(
        junction):
    """§ 3.1: a structure pair saved from a finished relaxation -- here by
    `molbuilder xv2xyz --from-run`, as the Results tab exports one, and a
    frame set written from it -- is a citation, and its record defaults the
    transport template exactly as the run it was saved from does: one reader
    of the recorded contract (`parse.contract.contract_of`), so the two kinds
    cannot default a template differently.  Its pseudopotentials come from
    the library named at init, the person's; its record names its kind and
    frame count."""
    from molbuilder.template import one, read_template, select
    from molbuilder.transport.compose import load_compose_record
    by_run = read_template(junction.template_at_init)
    by_pair = read_template(junction.pair_template)
    def cited(tmpl):
        # THE RECORDED CONTRACT'S ANSWERS -- the pseudopotentials apart: a
        # cited run's travel with it, a pair's are the person's directory
        # (§ 3.1; asserted below).
        return {it.name: it.value for it in select(tmpl, engine="siesta")
                if it.source == "cited" and it.name != "psml_lib"}
    assert "mixing_weight" in cited(by_run) and "mesh_cutoff" in cited(by_run)
    assert cited(by_pair) == cited(by_run)
    # ...THE RELAXATION'S, never the vibration's that wrote the set.
    assert cited(by_pair)["pulay_history"] == RELAXED_WITH["pulay_history"] \
        != _VIBRATED_HISTORY, cited(by_pair)
    psml = one(by_pair, "psml_lib")
    assert (psml.value, psml.source) == ("pseudopotential", "person")
    record = load_compose_record(junction.from_pair.bundle,
                                 citation=junction.frame_set,
                                 tree_root=junction.tree)
    assert record is not None
    assert (record.provenance["kind"], record.provenance["frames"]) == (
        "pair", _N_FRAMES)


#: THE ATOM FREED in the rows below: the right block's atom next to the
#: bridge, which the relaxation held.
_FREED = _at(_LEAD + _WIRE)


@pytest.mark.parametrize("change, severity, words, as_the_deck", [
    ("hold", "info", "holds 21: every atom it held, and 1 more", False),
    ("label", "info", "holds 21: every atom it held, and 1 more", False),
    ("free", "warn", f"leaves atom index {_FREED} (H) of them free", False),
    ("free", "warn", f"leaves atom index {_FREED} (H) of them free", True),
], ids=["holds-more-for-the-spectrum",
        "holds-more-by-the-spectrums-own-label",
        "frees-an-atom-the-relaxation-held",
        "names-it-in-your-order-on-the-decks-sorted-copy"])
def test_a_vibration_of_the_relaxed_pair_is_judged_by_what_it_held(
        junction, change, severity, words, as_the_deck):
    """`engines/vibration.md` § 2.3a, on the road it was written for: the
    junction relaxed with every atom held but the middle two, saved as a
    pair whose `info.relaxation` record names the atoms the relaxation held
    (`held_atom_keys`) -- history the labels do not change.  Holding one
    middle atom more for the spectrum -- in `frozen_atoms`, or by the
    spectrum's own label, `frozen_for_spectrum`, which the vibration holds
    with it -- is the partial Hessian over fewer atoms, every one balanced:
    information.  Freeing the right electrode's
    atom next to the bridge, which the relaxation held, is a warning naming
    it: its force was never balanced -- named in the user order also when the
    check is asked of the deck's held-first copy, as prep asks it, where that
    atom stands at another index (`model/atom-index.md` § 4.2, I3: the sorted
    order never reaches a person)."""
    from molbuilder.config.siesta import SiestaConfig
    from molbuilder.validation import validate
    from molbuilder.workingcopy_structure import StructureCodec
    s = StructureCodec().load(junction.tree / junction.pair)
    held = set(s.label(FROZEN_LABEL))
    assert len(held) == 20 and _FREED in held, sorted(held)
    if change == "label":
        s.set_label(FROZEN_FOR_SPECTRUM_LABEL, [_at(_LEAD + _WIRE // 2 - 1)])
    else:
        s.set_label(FROZEN_LABEL, held | {_at(_LEAD + _WIRE // 2 - 1)}
                    if change == "hold" else held - {_FREED})
    if as_the_deck:
        from molbuilder.kind_table import atom_order
        from molbuilder.transport.sort import sort_by
        s = sort_by(s, atom_order("vibration", "siesta")).structure
        # the row's premise: in the copy the freed atom has another index
        assert s.map_from_user_index([_FREED]) != [_FREED]
    cfg = SiestaConfig(system_label="J", psml_lib="pseudopotential",
                       already_relaxed=True, **RELAXED_WITH)
    found = [i for i in validate(s, cfg, calculation="vibration", stated=frozenset())
             if i.message.startswith("The relaxation held")]
    assert [(i.severity, words in i.message) for i in found] == [
        (severity, True)], found


def test_a_pair_whose_relaxation_left_an_electrode_atom_free_is_said(
        junction, tmp_path):
    """`engines/transport.md` § 1.1, Step 0: a lead is the bulk its
    relaxation held still, and the record says which atoms that was -- so a
    pair saved from the relaxation whose electrode label is then widened by
    the wire's two atoms beside it, the one the relaxation moved held now
    too, is said at the citation, naming that atom, and composed all the
    same: never a stop (the user, 2026-11-18).  The silent failure (plan
    V1.43): the label alone was read, and the pair composed a lead out of an
    atom nothing held while the bridge relaxed.  And every later prep says
    it too: the composition's record keeps what composing said, which no
    later prep can measure again (the starting geometry does not travel)."""
    import shutil

    from molbuilder.transport.compose import (compose_junction,
                                              junction_said,
                                              load_compose_record,
                                              write_compose_record)
    from molbuilder.workingcopy_structure import StructureCodec
    s = StructureCodec().load(junction.tree / junction.pair)
    moved, beside = _at(_LEAD + 1), _at(_LEAD)
    assert moved not in s.label(FROZEN_LABEL) and beside in s.label(FROZEN_LABEL), (
        sorted(s.label(FROZEN_LABEL)))
    s.set_label("L-electrode",
                set(s.label("L-electrode")) | {beside, moved})
    s.set_label("bridge", [i for i in s.label("bridge")
                           if i not in (beside, moved)])
    s.set_label(FROZEN_LABEL, set(s.label(FROZEN_LABEL)) | {moved})
    where = junction.tree / "P" / "relabelled"
    try:
        StructureCodec().write(s, where / "relabelled.xyz")
        composed = compose_junction("P/relabelled/relabelled.xyz",
                                    tree_root=junction.tree, engine="siesta")
    finally:
        shutil.rmtree(where, ignore_errors=True)
    said = " ".join(junction_said(composed))
    assert "NOT FROZEN in the relaxation" in said, said
    assert f"atom index {moved} (H)" in said, said
    base = tmp_path / "calc"
    base.mkdir()
    write_compose_record(base, composed)
    back = load_compose_record(base, citation="P/relabelled/relabelled.xyz")
    assert back is not None and junction_said(back) == junction_said(
        composed), (back, junction_said(composed))


def _prepared_decks(run, stage):
    """The decks ``stage`` prepared: its one deck in the folder prep wrote
    for it (`Calculation.home`), or each of its prepared points'
    (`jobset.points.rung_points_of`, `transport.stages.point_folders`) --
    named by the run's one naming door (`runfiles.RunNames`)."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.points import rung_points_of
    from molbuilder.transport.stages import point_folders
    calc = open_calculation(run.bundle)
    home = calc.home(stage)
    folders = [f for f, _pt in point_folders(home.dir,
                                             rung_points_of(calc, stage))]
    return [f / home.names.name(".fdf") for f in (folders or [home.dir])]


#: The ladder's rungs, a tab each (`engines/transport-tab.md` § 4).
_RUNGS = TRANSPORT_STAGES


def _tab_rows():
    """``(rung, item)`` of every value a rung's tab offers as a control,
    asked of the tab's own schema (`catalogue_to_form_schema`, the rung
    surface) -- so an item added tomorrow is a row the day it appears -- but
    those whose effect is real and elsewhere
    (`support.form_fields.NOT_IN_THE_DECK`, each with its reason)."""
    from molbuilder.web.blueprints._shared import catalogue_to_form_schema
    from support.form_fields import NOT_IN_THE_DECK
    rows = []
    for rung in _RUNGS:
        schema = catalogue_to_form_schema(
            "siesta", f"t-{rung}", calculation="transport", surface="rung",
            rung=rung)
        rows += [(rung, field["name"])
                 for section in schema["sections"]
                 for field in section["fields"]
                 if not field.get("locked")
                 and ("siesta", field["name"]) not in NOT_IN_THE_DECK]
    return rows


def _the_decks_a_person_sets(tree, cite: str, client):
    """THE DECKS A PERSON'S VALUES ARE ASKED OF -- a calculation described
    citing the relaxation ``cite``, its spin restricted as the others',
    every group prepared and none launched; each rung's decks as they render
    with nothing set, prepared again with nothing set, with each value the
    shared panel offers set alone in the template of a copy of it
    (`support.real_runs.copy_of`), and with each value a rung's tab offers
    set alone on it (the rows below)."""
    from support.road import described
    # AT A VOLTAGE AS WELL AS AT ZERO, each its own device run: TranSIESTA
    # reads its bias window only under bias (`engines/transport.md` § 6.1),
    # so an item it offers is read in the device's deck under bias.
    probe = RealRun(tree=tree, bundle=described(
        tree, "P/transport/D", name="D", calculation="transport",
        structure=cite, bias=",".join(f"{v:g}" for v in _BIAS),
        psml_lib=None, execution={"mpi_np": 1, "omp_threads": 1}))
    set_by_the_person(probe.bundle,
                      {"spin_treatment": "restricted"})
    prepped(probe, "prep", stages=(*_RUNGS,))
    probe.unset = {rung: [d.read_text()
                          for d in _prepared_decks(probe, rung)]
                   for rung in _RUNGS}
    # ...PREPARED AGAIN WITH NOTHING SET, every group...
    prepped(probe, "again", stages=(*_RUNGS,))
    probe.again = {rung: [d.read_text()
                          for d in _prepared_decks(probe, rung)]
                   for rung in _RUNGS}
    # ...EACH VALUE THE SHARED PANEL OFFERS, set alone in the template of a
    # copy of it, every group prepared again (`_shared_rows`)...
    probe.shared = {name: _set_in_the_template(probe, name)
                    for name in _shared_rows()}
    # ...AND EACH VALUE A RUNG'S TAB OFFERS, set alone on that rung, its
    # group prepared again (`_tab_rows`).
    unset = (probe.bundle / "task.json").read_text()
    probe.set = {(rung, name): _set_on_its_tab(probe, client, unset,
                                               rung, name)
                 for rung, name in _tab_rows()}
    return probe


def _another_than_runs(probe, rung: str, name: str, task: dict):
    """``(item, was, value)``: what ``rung`` runs for ``name`` with nothing
    set on it, and a value one step from it among what a transport
    calculation offers (`support.form_fields`, `template.offered`).  WHAT
    RUNS for a blank item is what answers it: the engine's own default the
    catalogue states (`engine_default`); else the item's documented
    default."""
    from molbuilder.resolve import resolved_ladder
    from molbuilder.task import Task
    from molbuilder.template import catalogue, offered, one
    from support.form_fields import another_value
    template = (probe.bundle / "D.template.toml").read_text()
    item = one(catalogue(), name, engine="siesta")
    was = getattr(dict(resolved_ladder(template, Task.from_dict(task)))[rung],
                  name)
    if was is None:
        was = item.engine_default[0] if item.engine_default else item.default
    return item, was, another_value(
        item, was, choices=offered(item, "siesta", "transport") or None)


def _set_on_its_tab(probe, client, unset: str, rung: str, name: str):
    """``name`` set alone on ``rung`` of the calculation described as
    ``unset`` (its ``task.json``), as the tab writes it -- through Task
    setup's save, a value one step from what the rung runs now
    (:func:`_another_than_runs`), among the rung's own -- a tab offers no
    run setting, the run card's (`execution/job-request.md` § 2) -- and the
    rung's group prepared again: ``{was, value, saved, said, decks}``, the
    decks' texts as prep wrote them."""
    from support.road import read_request, save_both
    task = json.loads(unset)
    _item, was, value = _another_than_runs(probe, rung, name, task)
    stage = next(s for s in task["stages"] if s["name"] == rung)
    stage["overrides"] = {name: value}
    task["varies"] = [name]
    saved = save_both(probe.bundle, task, read_request(probe.bundle), client)
    said = prepped(probe, f"{rung} {name}", stages=(rung,), taken=False)
    return {"was": was, "value": value,
            "saved": (saved.status_code, saved.get_json()), "said": said,
            "decks": [d.read_text() for d in _prepared_decks(probe, rung)]}


@pytest.mark.parametrize("rung, name", _tab_rows(),
                         ids=lambda v: str(v))
def test_every_value_a_rungs_tab_offers_reaches_its_deck(junction, rung,
                                                         name):
    """A value set on a rung's tab changes what that rung's engine reads
    (`engines/transport-tab.md` § 4: a tab offers the items its rung owns
    and the items any rung may set; `engines/transport-tab.md` § 10: the deck writes each rung its
    own).  Each row is one value set alone on one rung, as the tab writes it,
    one step from what the rung runs with nothing set, and that rung's group
    prepared again (`_set_on_its_tab`); its decks, where
    prep wrote them, are asked whether the engine now reads another input
    than with nothing set in at least one of them, by the gather's own
    question (`siesta.engine_input.engine_input_differences`, `engines/transport.md` § 6.1) -- the
    probe is described at a voltage as well as at zero, so an item the engine
    reads under bias alone is read in one.
    THE SILENT FAILURE: a rung's layout is a hand list of items in
    `transport/deck.py` beside the catalogue's `stages`, so an item the tab
    offers and the layout leaves out is set, stored, and never written --
    the run takes the engine's default and nothing says so (`engines/transport.md` § 3.4.2: an item
    absent from a stage's layout is not written).  Found 2026-10-16:
    `TBT.Progress` taken out of the transmission's section turned no test
    red."""
    from molbuilder.siesta.engine_input import engine_input_differences
    row = junction.probe.set[(rung, name)]
    assert row["value"] is not None and row["value"] != row["was"], row
    assert row["saved"][0] == 200, row["saved"]
    assert row["said"].exit_code == 0, row["said"].output
    unset = junction.probe.unset[rung]
    assert len(row["decks"]) == len(unset), row["decks"]
    assert any(engine_input_differences(before, deck)
               for before, deck in zip(unset, row["decks"])), (
        f"{rung}: {name} set to {row['value']!r} (it ran {row['was']!r}) -- "
        f"no deck of the rung gives the engine another input")


#: Shared values this junction admits no other value for, each with why.
_NO_OTHER_VALUE_HERE = {
    "species_order":
        "the junction holds one element, H: there is no other order",
    "unpaired_electrons":
        "the probe states restricted, which holds 0 alone -- any other "
        "count is refused (`science/chemistry-correctness.md` ES5); a "
        "stated count is written as stated only under unrestricted, "
        "TranSIESTA's stop said as information (ES6, `engines/transport.md` "
        "§ 3.1's spin note), which the probe does not run -- so no value of "
        "its own reaches a deck here",
}


def _shared_rows():
    """Every value the shared panel offers as a control
    (`catalogue_to_form_schema`, the shared surface), but those whose
    effect is real and elsewhere (`support.form_fields.NOT_IN_THE_DECK`)
    and those this junction admits no other value for
    (`_NO_OTHER_VALUE_HERE`)."""
    from molbuilder.web.blueprints._shared import catalogue_to_form_schema
    from support.form_fields import NOT_IN_THE_DECK
    schema = catalogue_to_form_schema("siesta", "t-shared",
                                      calculation="transport",
                                      surface="shared")
    return [field["name"] for section in schema["sections"]
            for field in section["fields"]
            if not field.get("locked")
            and ("siesta", field["name"]) not in NOT_IN_THE_DECK
            and field["name"] not in _NO_OTHER_VALUE_HERE]


def _set_in_the_template(probe, name: str):
    """``name`` set alone in the template of a copy of the calculation as
    described and prepared (`support.real_runs.copy_of`), as a person sets
    it there (the shared panel edits the template, `engines/transport-tab.md`
    § 3), every group prepared again: ``{was, value, said, decks}``,
    the decks of every rung that reads the item (`template.reads`)."""
    from molbuilder.template import catalogue, one, reads
    task = json.loads((probe.bundle / "task.json").read_text())
    item = one(catalogue(), name, engine="siesta")
    readers = [r for r in _RUNGS if reads(item, "siesta", "transport", r)]
    _item, was, value = _another_than_runs(probe, readers[0], name, task)

    def set_alone(c):
        set_by_the_person(c.bundle, {name: value})
        prepped(c, f"shared {name}", stages=(*_RUNGS,), taken=False)
    c = copy_of(probe, f"shared-{name}", set_alone)
    return {"was": was, "value": value, "said": c.said[f"shared {name}"],
            "decks": {r: [d.read_text() for d in _prepared_decks(c, r)]
                      for r in readers}}


@pytest.mark.parametrize("name", _shared_rows())
def test_every_shared_value_reaches_every_deck_that_reads_it(junction,
                                                             name):
    """A value set on the shared panel -- in the calculation's template --
    changes what every rung that reads it gives its engine
    (`engines/transport-tab.md` § 10: one value, every rung; `engines/transport.md` § 2a.13 Class
    A).  Each row is one value set alone in the template and every group
    prepared again (`_set_in_the_template`); each reading rung's deck is
    asked, as the rung rows ask theirs.  THE SILENT FAILURE: a rung's
    layout leaves out a shared item it reads -- `electronic_temperature`
    out of the transmission's section, `electrodes_bulk` out of the TBtrans
    or TranSIESTA section -- and that rung runs on the engine's own value
    while every other rung runs on yours."""
    from molbuilder.siesta.engine_input import engine_input_differences
    row = junction.probe.shared[name]
    assert row["value"] is not None and row["value"] != row["was"], row
    assert row["said"].exit_code == 0, row["said"].output
    for rung, decks in row["decks"].items():
        unset = junction.probe.unset[rung]
        assert len(decks) == len(unset), (rung, decks)
        for before, deck in zip(unset, decks):
            assert engine_input_differences(before, deck), (
                f"{rung}: {name} set to {row['value']!r} (it ran "
                f"{row['was']!r}) -- the deck gives the engine the same "
                f"input")


def test_preparing_again_with_nothing_set_changes_no_deck(junction):
    """Every group prepared again with nothing changed gives every rung's
    engine the same input -- the premise each row above stands on: a
    difference a row finds is its value's, not one a second prep makes on
    its own (`engines/transport.md` § 6.1, *the same engine input*)."""
    from molbuilder.siesta.engine_input import engine_input_differences
    probe = junction.probe
    for rung in _RUNGS:
        assert len(probe.unset[rung]) == len(probe.again[rung]) > 0, rung
        for before, again in zip(probe.unset[rung], probe.again[rung]):
            assert engine_input_differences(before, again) == [], rung


def test_each_scf_stage_writes_its_own_mixer_and_the_transmission_none(
        junction):
    """SCF-RUNG (`engines/transport.md` § 2a.13 Class C, `engines/transport-tab.md` § 4; TD12):
    with several stages' own mixing weights set at once, each stage's decks
    state its own value exactly and no other's; a stage that sets none
    writes the template's -- the cited run's 0.1, TD6; and the transmission,
    which runs no SCF, writes none -- what the rows above, one value at a
    time and asking only that the input changed, do not ask.  Each deck is read
    through the one fdf reader (`parse.fdf.parse_fdf_params`).  The
    mechanism once sent the T(E) window to the device's deck.

    AND WHAT EACH TRANSMISSION POINT'S RUN SAID IT WOULD READ: the run
    script's record in its session log lists the settings its step reads
    -- a TBtrans step's, never an SCF's (`model/parse.md` § 5d.3a: *"A row
    per catalogue item the rung reads ... by the one rule
    `template.reads`"*; 2.64.0, untested before on a TBtrans step built
    through prep).  The silent failure: a TBtrans run's record listing the
    SCF mixer it never reads, so a person reads a setting into a result it
    played no part in."""
    from molbuilder.parse.fdf import parse_fdf_params
    from molbuilder.runs import run_of
    from molbuilder.deck_record import read_parameters_fence
    from molbuilder.template import catalogue, one, reads
    want = {**_OWN_MIXING, "electrode_R": RELAXED_WITH["mixing_weight"],
            "transmission": None}
    for stage, weight in want.items():
        decks = _prepared_decks(junction, stage)
        assert decks, stage
        for deck in decks:
            got = parse_fdf_params(deck.read_text()).mixing_weight
            assert (got is None if weight is None
                    else got == pytest.approx(weight)), (deck, got, weight)
    for v in _BIAS:
        log = run_of(_point(junction, "transmission", v)).session_log
        assert log is not None, v
        fenced = [r["item"] for r in read_parameters_fence(log.read_text())]
        assert "transmission_n_points" in fenced, (v, fenced)
        assert "mixing_weight" not in fenced, (v, fenced)
        assert all(reads(one(catalogue(), n, engine="siesta"), "siesta",
                         "transport", "transmission") for n in fenced), (
            v, fenced)


def test_every_rung_of_the_junction_states_its_order(junction):
    """`model/atom-index.md` § 4.2, I5, I7: every rung written from the
    composed junction -- the seed, and the device's and the transmission's
    points, which a later prep renders from the composition record -- states
    in its deck the order record of TranSIESTA's order, the chain's
    (:data:`_LISTED`); a lead's deck, a cell of its own, states none.  The
    silent failure: a rung whose deck states no order, so its run reads as
    yours while its atoms are in TranSIESTA's.  Each run asked through the
    run door (`runs.run_of`) and its reader (`runs.declared`)."""
    from molbuilder.runs import declared, run_of
    from molbuilder.transport.stages import Point
    runs = ([(junction.attempt(s), w) for s, w in
             (("seed", _CHAIN), ("electrode_L", None), ("electrode_R", None))]
            + [(junction.attempt(rung) / Point(volts=v).rel, _CHAIN)
               for rung in ("device", "transmission") for v in _BIAS])
    for where, want in runs:
        got = declared(run_of(where)).atom_order
        assert (None if got is None else got.to_dict()) == want, where


def test_a_launched_rung_of_points_is_prepared_again_for_its_job_request(
        junction):
    """`execution/job-request.md` § 5: a launched group, its job request
    changed, is prepared again -- every member rendered anew, no run opened,
    the next launch opening the next -- on a rung that runs per point as on
    any other.  The silent failure: a run opened under the finished ones, so
    the stage reads as prepared and never launched, and the transmission's
    gather refuses the device's newest run as never launched.

    MUTATION THIS MUST FAIL AGAINST: a rung of points prepared again opening
    a run whatever its runs were."""
    c = junction.request_changed
    said = c.said["prep device again"]
    assert said.exit_code == 0, said.output
    assert c.said["runs after"].output == c.said["runs before"].output, (
        c.said["runs before"].output, c.said["runs after"].output)
    assert "prepared, not launched" not in c.said["status device"].output, (
        c.said["status device"].output)


def test_with_every_group_finished_a_change_to_the_last_is_still_said(
        junction):
    """`execution/job-system.md`, *The next step*: with every group
    finished the last says so and names `summarize task` -- and, after its
    step, what is not as prepared, never in its step's place.  The
    transmission's run card changed after every group finished: `status`
    says both.  The silent failure: *gather the results* alone -- a summary
    gathered with nothing said of the change."""
    said = junction.last_changed.said["status"]
    assert said.exit_code == 0, said.output
    assert "finished -- every group has; gather the results" in said.output, \
        said.output
    assert ("changed since prepared: transmission: run card max_memory_mb: "
            "not stated → 4000 -- its runs computed it as prepared") \
        in said.output, said.output


def test_a_sweep_saved_after_the_device_ran_once_is_refused_at_its_launch_naming_every_way(
        junction):
    """`web/task-setup.md` § 8, `engines/transport.md` § 2a.11 (a run made
    once answers another voltage only for a rung bias does not change): the
    device run once at 0 V; 0 and 0.2 V self-consistent then saved on Task
    setup, which writes it, and the transmission prepared as a sweep.  Its
    launch is refused -- the device holds no run at 0.2 V -- naming every
    way to compute it, the extension first, as Save and prep name them.
    THE SILENT FAILURE: the 0 V Hamiltonian handed to the 0.2 V point and
    called self-consistent; or a refusal naming the restore alone, the
    cheap way that keeps every run unsaid."""
    c = junction.swept_after_once
    assert c.saved.status_code == 200, c.saved.get_json()
    said = c.said["launch transmission dry"]
    words = " ".join(said.output.split())
    assert said.exit_code != 0, said.output
    for w in ("holds no point at 0.2 V",
              "To compute it as described now, extend it on the Transport "
              "tab",
              "start group"):
        assert w in words, (w, said.output)


def test_a_voltage_added_after_the_device_ran_is_saved_and_said(junction):
    """`web/task-setup.md` § 8 (the user, 2026-12-08: "just be explicit to
    user that what could broken"): a voltage added on Task setup after the
    device ran is written by Save, which says what it means -- the device
    ran at its points and its runs stay so, prep does not prepare it again
    with 0.4 V, and the ways to compute it: an extension, which reuses the
    runs, or the group started from the beginning, the state before its
    first launch.  Then a prep of the device is refused in the same words
    (`job-system.md`, *Changed after it ran*), and an extension of the
    calculation says it computed the voltages its runs did, never 0.4 V
    (`engines/transport-reuse.md` § 4).  THE SILENT FAILURES: the edit refused
    though nothing breaks until a prep; written with nothing said; or an
    extension told 0.4 V was computed and copying nothing for it."""
    c = junction.point_added
    said = c.saved.get_json()
    assert c.saved.status_code == 200, said
    assert 0.4 in c.written["bias"]["voltages_v"], c.written
    ran = "\n".join(said["ran"])
    for words in ("`device` has run, and the description now gives it "
                  "otherwise -- points:",
                  "0.4 V",
                  "Prep does not prepare `device` again as described now",
                  "extend it on the Transport tab",
                  "molbuilder checkpoint save -p",
                  "molbuilder checkpoint restore -p",
                  "molbuilder jobset prep task --group"):
        assert words in ran, ran
    prep = c.said["prep device again"]
    assert prep.exit_code != 0, prep.output
    for words in ("its points now are not the ones its runs ran -- added:",
                  "its runs are of one calculation",
                  "extend it on the Transport tab"):
        assert words in prep.output, prep.output
    assert "computed" in c.extension_says, c.extension_says
    assert "0.4 V" not in c.extension_says, c.extension_says


@pytest.mark.parametrize("row", _ANOTHER_INPUT, ids=lambda r: r["name"])
def test_an_upstream_changed_since_its_prep_is_taken_and_said(junction, row):
    """`engines/transport.md` § 6.1, *the same engine input*: a transport
    rung's launch takes an upstream run when it ran the deck prep wrote for
    the upstream -- a prepared calculation is read from what prep wrote
    (`job-system.md` § 3).  Each row of `_ANOTHER_INPUT` -- a number, a
    block -- changed in the template after the device ran, the transmission
    prepared again: its dry launch takes the device's run as it ran, and
    says, before it runs, the device's change since its prep, naming the
    item *(the user, 2026-12-07: "inconsistency in template can be
    reported, but there is no reason for a fully prepped run to be
    broken")*.  The silent failure: the change not said -- a transmission
    integrating a device Hamiltonian computed on another mesh or k-grid
    with nothing to show it; or a prepared run refused."""
    said = junction.another[row["name"]]
    assert said.exit_code == 0, said.output
    assert (f"device, whose run transmission takes: changed since "
            f"prepared: {row['item']}:") in said.output, said.output


def _same_engine_input_cases():
    import tomllib
    data = Path(__file__).parent / "data" / "same_engine_input.toml"
    return tomllib.loads(data.read_text())["case"]


@pytest.mark.parametrize("case", _same_engine_input_cases(),
                         ids=lambda c: c["name"])
def test_the_geometry_is_compared_where_siesta_places_it(junction, case):
    """`engines/transport.md` § 6.1: the atoms' places are compared in Å,
    each within 10⁻⁶ Å (`structure.SAME_PLACE_ANG`).  The device's deck
    rendered from the recorded junction, and again from it with one bridge
    atom moved along x by the row's distance, through the one builder
    (`gather.rung_deck_now`) -- nothing written.  The silent failure: a
    device run on another geometry taken as this one's, or a run refused
    for the rounding of a box placed again."""
    import dataclasses

    from molbuilder.transport.gather import composed_junction, rung_deck_now
    from molbuilder.siesta.engine_input import engine_input_differences
    from molbuilder.transport.sort import REGION_BRIDGE
    base = junction.single.bundle
    from molbuilder.calculation import open as open_calculation
    calc = open_calculation(base)
    composed = composed_junction(calc)
    atom = composed.junction.label(REGION_BRIDGE)[0]
    positions = np.array(composed.junction.positions, dtype=float)
    positions[atom, 0] += case["moved_ang"]
    moved = dataclasses.replace(
        composed, junction=composed.junction.replace(positions=positions))
    differs = engine_input_differences(
        rung_deck_now(calc, "device", composed),
        rung_deck_now(calc, "device", moved))
    if case.get("names"):
        assert any(case["names"] in d for d in differs), differs
    else:
        assert differs == [], differs


def test_every_difference_between_two_decks_is_said(junction):
    """`engines/transport.md` § 6.1, *the same engine input*: the device's
    deck rendered now under bias, through the one builder
    (`gather.rung_deck_now`), against the same deck with its contour's spacing
    and method changed.  Another calculation, each difference named.  The
    silent failure: a real difference taken as none, or only the first said."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.transport.gather import composed_junction, rung_deck_now
    from molbuilder.siesta.engine_input import engine_input_differences
    from molbuilder.transport.rung import frames_had
    from molbuilder.transport.stages import described_points
    base = junction.bundle
    calc = open_calculation(base)
    point = next(p for p in described_points(calc.task, "device",
                                        frames=frames_had(calc))
                 if p.volts == 0.2)
    ran = rung_deck_now(calc, "device", composed_junction(calc), point=point)
    now = ran
    for old, new in (("delta 0.01 eV", "delta 0.02 eV"),
                     ("method mid-rule", "method simpson-mix")):
        assert old in now, (old, now)
        now = now.replace(old, new)
    differs = engine_input_differences(ran, now)
    for name in ("block TS.Contour.nEq.line, row 3",
                 "block TS.Contour.nEq.line, row 4"):
        assert any(name in d for d in differs), (name, differs)
    assert len(differs) == 2, differs


def test_each_leads_measurements_reach_the_card_under_its_name(junction):
    """The lead gate's measurements are `info` findings of the card's
    answer, each lead's prefixed with the lead it is about
    (`engines/transport-tab.md` § 2; `web/web-api.md`,
    `/api/transport/describe_attempt`'s `findings`: *"each lead's period
    `info` and seam at its weight"*).  THE SILENT FAILURE: a seam verdict
    said with no lead named, so the person cannot tell which lead's block
    does not continue its crystal."""
    body = json.loads(junction.said["describe_attempt"].output)
    assert junction.said["describe_attempt"].exit_code == 200, body
    assert body["citation"] == junction.cite, body
    measured = [f["message"] for f in body["findings"]
                if f["severity"] == "info"]
    for lead in ("L-electrode", "R-electrode"):
        assert any(m.startswith(f"{lead}: the periodic seam")
                   for m in measured), measured


@pytest.mark.parametrize("volts", _BIAS, ids=["at 0 V", "under bias"])
def test_the_file_estimate_is_the_engines_own(junction, volts):
    """`engines/transport.md` § 2a.11, *What it costs*: the size a lead's surface
    Green's function file will have, from the device deck as prep writes it and
    the lead's orbital count, is what TranSIESTA itself prints at the run's start
    -- SIESTA's units are 1024-based, and its print adds a few KiB of header to
    the matrices.

    THE SILENT FAILURE: a person told the wrong scratch size before a run that
    fills its disk."""
    from molbuilder.jobset.naming import stage_home
    from molbuilder.parse import detect
    from molbuilder.runs import run_of
    from molbuilder.task import of as task_of
    from molbuilder.transport.gf_files import estimate_from
    from support.replay import output_lines
    lead_out = run_of(junction.attempt("electrode_L")).stdout
    orbitals = detect(str(lead_out)).parse(str(lead_out)).runtime_info[
        "n_orbitals"]
    folder = _point(junction, "device", volts)
    names = stage_home(junction.bundle, task_of(junction.bundle),
                       "device").names
    deck = folder / names.name(".fdf")
    printed = [_G.TS_GF_SIZE.match(ln) for ln in output_lines(folder)
               if _G.TS_GF_SIZE.match(ln)]
    assert len(printed) == 2, printed
    unit = {"kB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}
    estimate = estimate_from(deck, orbitals)
    for m in printed:
        header = float(m.group(1)) * unit[m.group(2)] - estimate
        assert 0 <= header <= 6 * 1024, (m.groups(), estimate)


def test_a_bias_list_starts_from_equilibrium(junction):
    """`engines/transport.md` § 3, *Gotchas*: ``--bias`` must start at
    ``0.0`` -- a list starts from equilibrium, which each voltage then
    continues from.  The silent failure: a sweep described from a voltage
    with no equilibrium point, its first point starting from nothing it
    can continue."""
    r = junction.said["bias not from 0"]
    assert r.exit_code != 0 and "must start at 0.0" in r.output, r.output


# --------------------------------------------------------------------- #
#  The sweep -- one run, its points inside (§ 2a.11)                     #
# --------------------------------------------------------------------- #

def _point(run, stage, v, frame=None):
    """The point at voltage ``v`` -- of frame ``frame``, a frame set's -- in
    ``stage``'s first run (`RealRun.attempt`, `transport.stages.Point.rel`)."""
    from molbuilder.transport.stages import Point
    return run.attempt(stage) / Point(frame=frame, volts=v).rel


def test_a_sweep_is_one_run_its_points_inside(junction):
    """The device's run holds a folder per voltage, each with what the rungs
    downstream take from it; `status` says how many points are done.  Each
    point's progress log -- the seed prep writes for a viewer, which SIESTA
    never writes to -- is in the run's point, the run it opens, and none is
    left in the point's folder below the stage (`project-layout.md` § 1.0:
    *"A product has one home: its run ... the progress log `prep` seeds for
    a viewer goes into the run it opens"*)."""
    from molbuilder.jobset.naming import stage_home
    from molbuilder.runfiles import WRITTEN, role_of
    from molbuilder.task import of as task_of
    from molbuilder.transport.stages import Point
    task = task_of(junction.bundle)
    label = task.label
    home = stage_home(junction.bundle, task, "device").dir
    progress = {a.role for a in WRITTEN if a.output == "progress"}
    for v in _BIAS:
        p = _point(junction, "device", v)
        for suffix in (".TS.HSX", ".TSDE"):
            assert (p / f"{label}{suffix}").is_file(), (p, suffix)
        assert any(role_of(f.name) in progress for f in p.iterdir()), p
        prepared = home / Point(volts=v).rel
        left = [f.name for f in prepared.iterdir()
                if role_of(f.name) in progress]
        assert left == [], (prepared, left)
    _said(junction, "status device", "2 of 2 points done")


@pytest.mark.parametrize("step, under", [
    ("launch seed and leads", "launch/"),          # a group's walk
    ("launch device", "04_device/launch/"),        # a sweep's points
])
def test_a_walk_run_here_names_its_log(junction, step, under):
    """A group's walk and a sweep's say where their members' output goes --
    the walk's log under `launch/`, which the walk writes, its own errors
    among it (`execution/job-system.md` § 6.0).  The silent failure: a walk
    left in the background, its output's place unsaid."""
    said = junction.said[step].output
    log = next((ln.split("the walk's output: ", 1)[1].strip()
                for ln in said.splitlines() if "the walk's output: " in ln),
               None)
    assert log is not None and log.startswith(under), said
    assert (junction.bundle / log).is_file(), log


def test_a_walk_of_points_is_placed_at_prep_its_walls_summed(junction):
    """A run of points goes to a queue as one job walking every point, its
    wall the points' summed (`job-system.md` § 6.0): prep places that one
    request on the queue it names and says its fit -- on a queue shorter
    than the sum, the wall it is over, with the numbers -- before anything
    is sent; the scheduler decides (`scheduler.md` R6)."""
    r = junction.walk.said["prep on short"]
    assert r.exit_code == 0, r.output
    for words in (f"one job walking its {len(_BIAS)} points (each "
                  f"point's time limit, summed)", "-t 0-01:20:00",
                  "1h20m is over short's time limit (01:00:00)"):
        assert words in r.output, r.output


def test_a_walk_of_points_is_written_at_prep_as_the_one_header_launch_sends(
        junction):
    """On a queue that takes it, prep writes the walk's one header -- the
    summed wall, the queue it names -- and prints every value of it, so
    launch sends it as it is (`submission.md` S4); and it is the run's one
    header: no point carries one of its own, which nothing sends."""
    from molbuilder.scheduler.kinds import kind
    r = junction.walk.said["prep on long"]
    assert r.exit_code == 0, r.output
    lines = kind("slurm").directive_lines_of(junction.walk.header or "")
    assert "#SBATCH -t 0-01:20:00" in lines, lines
    assert "#SBATCH -p cpu" in lines and "#SBATCH -q long" in lines, lines
    assert "header: " in r.output and "-t 0-01:20:00" in r.output, r.output
    assert junction.walk.point_headers == [], junction.walk.point_headers


def test_launched_again_warm_with_every_point_done_it_is_refused(junction):
    """`engines/transport.md` § 2a.11, *Launched again*: *"A warm launch with
    every point done is refused, naming the `--cold` line -- no run is
    opened with nothing to run in it"* (`execution/runs-of-points.md` § 3,
    operation 17).  THE SILENT FAILURE: an empty run opened as the stage's
    newest, which the transmission's gather then takes as the device's
    run."""
    r = junction.said["launch device again"]
    assert r.exit_code != 0, r.output
    assert "--cold" in r.output, r.output
    # THE DEVICE'S RUNS RIGHT AFTER IT: still the one that ran.
    assert junction.device_runs_after_refusal == [0]


def test_launched_cold_every_point_runs_again(junction):
    """`engines/transport.md` § 2a.11, *Launched again*: *"Cold (`--cold`),
    nothing is taken over and every point runs"* -- every point of the new
    run walked, each start written beside it: the 0 V point from the seed's
    density, what its run gathered (its `.gathered-from`; no start of its
    own, and nothing taken over -- no `taken_from` in the run's index), and
    the next from the point before it in this walk (its `.continued-from`).
    And the
    run itself continues from no run (`execution/runs-of-points.md` § 3,
    *What the run continues from*, 2.62.0: *"Points that start over take
    nothing: the run is launched, and not said to continue from the
    last"*) -- its launch record's `continued_from` null.  THE SILENT
    FAILURES: a done point taken over by a launch the person asked to
    compute again; a cold run recorded as continuing from the last."""
    from molbuilder.task import of as task_of
    label = task_of(junction.bundle).label
    device = stage_status(junction.bundle, "device")
    assert device.attempt == "run-1", device.attempt
    assert device.launch["continued_from"] is None, device.launch
    zero, then = (point_row(device, v) for v in _BIAS)
    assert zero["started_from"] is None and zero["done"], zero
    assert zero["taken_from"] is None, zero
    assert f"{label}.DM from 01_seed/run-0" in device.gathered, \
        device.gathered
    assert then["started_from"] == f"04_device/run-1/v{_BIAS[0]:g}", then


def test_a_device_launched_warm_then_cold_keeps_the_seeds_density(junction):
    """One voltage, so one run per launch: run 1, launched again warm,
    continues from run 0's own density and records only what the gather
    gave it beside that; run 2, launched again --cold, still takes every
    input its first launch gathered -- the seed's density and each lead's
    Hamiltonian, each from the run that made it (`job-system.md` § 5.4,
    *either way a transport rung keeps the inputs its first launch
    gathered*)."""
    from molbuilder.runs import folder_answer

    def record(n):
        """Run ``n``'s record, as the Results tab opens its folder."""
        return folder_answer(junction.single.attempt("device", n))["record"]

    def given(n):
        return {g["file"]: g["from"]
                for g in record(n)["deck"].get("gathered_from", [])}
    first = given(0)
    # WARM: it continues from run 0, its density run 0's own, and records
    # only what the gather gave it beside that -- the leads' Hamiltonians.
    warm = given(1)
    assert record(1)["computation"]["launch"]["continued_from"] == (
        "04_device/run-0")
    assert warm and not any(fn.endswith(".DM") for fn in warm), warm
    assert all(warm[fn] == first[fn] for fn in warm), (first, warm)
    # ...AND SAYS SO: the warm launch copied its own run's files alone, and
    # took the leads' Hamiltonians each from the run that made it -- the
    # line it printed and the ledger's `gathers` (`job-system.md` § 5.4;
    # the 2.40 review's BE3: they were said as copied from run 0, and the
    # ledger kept no source for them).
    import re
    from molbuilder.jobset import ledger
    said = junction.single.said["launch device again"].output
    copied = re.search(r"copied ([^;\n]*)", said)
    assert copied and not any(fn in copied.group(1) for fn in warm), said
    assert "took the inputs its kind gathered" in said, said
    entries = ledger.read(junction.single.bundle)
    again = max(i for i, e in enumerate(entries)
                if e.get("decision") == "continues"
                and e.get("stage") == "device")
    gathers = next(e for e in entries[again:]
                   if e.get("decision") == "gathers"
                   and e.get("stage") == "device")
    assert {c["file"]: c["from"] for c in gathers["carried"]} == warm, (
        gathers, warm)
    cold = given(2)
    assert cold == first, (first, cold)
    assert any(fn.endswith(".DM") and src == "01_seed/run-0"
               for fn, src in cold.items()), cold


def test_launched_again_warm_it_takes_the_done_points_over(junction):
    """§ 2a.11, *Launched again*: a device walk stopped after its first
    point, launched again warm -- the point done in the stopped run is taken
    over into the new run, its run index's `taken_from` naming the run that
    computed it; the point not done is walked in the new run, starting from
    the point before it in this walk; the stopped run is kept as it ended.
    And the new run continues from the stopped one, which it takes a point
    from (`execution/runs-of-points.md` § 3, *What the run continues from*,
    2.62.0: *"Warm, its own newest launched run ... but only where it takes
    something from it ... That is its launch record's `continued_from`
    (`run.json`), the run's one record of it"*).  The silent failures: a
    done point run
    again, or a point not done copied as done; a run holding a point it took
    over whose record names no run it came from.

    MUTATION THIS MUST FAIL AGAINST: the warm launch taking nothing over
    (the 0 V point recomputed, its start the seed's density)."""
    from molbuilder.runs import folder_answer
    c = junction.walk_stopped
    # THE STOP, as the walk's premise needs it: after the first point,
    # before the second.
    ended = junction.walk_ended
    first, second = (point_row(ended, v) for v in _BIAS)
    assert first["done"] and not second["done"], ended.points
    warm = c.said["launch device warm"]
    assert warm.exit_code == 0, warm.output
    device = stage_status(c.bundle, "device")
    assert device.attempts == [*ended.attempts, device.attempts[-1]], (
        ended.attempts, device.attempts)
    # THE NEW RUN: both points done -- the first taken over, naming the run
    # that computed it; the second walked from it.
    zero, then = (point_row(device, v) for v in _BIAS)
    assert zero["done"] and then["done"], device.points
    assert zero["taken_from"] == f"{ended.dir}/{first['folder']}", zero
    assert then["started_from"] == f"{device.dir}/{zero['folder']}", then
    assert device.launch["continued_from"] == (
        f"{ended.dir}/{ended.attempt}"), device.launch
    # THE STOPPED RUN, kept as it ended, as the Results tab opens its
    # points: its first point finished, its second not.
    state = {p["bias_v"]: (folder_answer(c.bundle / ended.dir / p["folder"])
                           ["status"] or {}).get("state")
             for p in (first, second)}
    assert state[_BIAS[0]] == "finished" and state[_BIAS[1]] != "finished", \
        state


def test_a_frame_sets_average_waits_for_every_frame(junction):
    """`engines/transport-results.md` § 5: a point not done is a gap in the family, and the average at
    that voltage waits for it -- never computed from the frames that happen
    to be there.  The record asked where the Results tab asks it, the
    frame set's device run and no transmission yet: at each voltage the
    average names every frame it waits for and holds no value.  The silent
    failure: an average holding a value no frame's transmission gave, or
    not naming the frames it waits for."""
    answer = junction.average_waiting
    assert answer["ok"], answer
    at = answer["record"]["average"]["at"]
    assert [e["bias_v"] for e in at] == list(_BIAS), at
    for e in at:
        assert e["waits_for"] == list(range(_N_FRAMES)), e
        assert e["transmission"] is None and e["conductance_g0"] is None, e


def test_a_selections_pdos_is_refused_before_its_reading_is_kept(junction):
    """`web/web-api.md`, `/api/transport/pdos` (`web/results.md` § 2.5):
    the transmission launched and nothing summarized, so no point's reading
    of its data file is kept -- the PDOS of a selection is refused by name,
    saying so.  The silent failure: a curve computed from no reading."""
    status, body = junction.pdos_before
    assert status == 400 and "not read yet" in body["error"], body


def test_the_transmission_takes_the_devices_newest_run_whole(junction):
    """Its first launch gathers from the device's newest run, and says
    which (`job-system.md` § 6.0, step 1)."""
    from molbuilder.task import of as task_of
    label = task_of(junction.bundle).label
    _said(junction, "launch transmission", "04_device/run-1")
    # EACH POINT'S DEVICE INPUT, from that run at its own voltage -- never
    # 0 V from one run and 0.2 V from another.
    transmission = stage_status(junction.bundle, "transmission")
    for v in _BIAS:
        took = point_row(transmission, v)["took"]
        assert f"{label}.TS.HSX from 04_device/run-1/v{v:g}" in took, \
            (v, took)


# --------------------------------------------------------------------- #
#  A frame set -- a point per frame and voltage (§ 2a.9, § 2a.11)        #
# --------------------------------------------------------------------- #

def _the_geometry_it_ran(point):
    """The first geometry step of the run in ``point``, read as the Results
    tab reads a run: the file that holds its result (`runs.openable`),
    parsed by the registry."""
    from molbuilder.parse import detect
    from molbuilder.runs import openable
    output, trail = openable(point)
    assert output is not None, trail
    steps = [fr for fr in detect(output).parse(str(output)).frames
             if fr.structure is not None]
    return np.asarray(steps[0].structure.positions, dtype=float)


def _the_set(junction):
    """The cited frame set, every frame, read through the codec."""
    from molbuilder.workingcopy_structure import StructureCodec
    return StructureCodec().load(junction.tree / junction.frame_set,
                                 frames=True)


def test_a_frame_sets_device_runs_a_point_per_frame_and_voltage(junction):
    """§ 2a.11's frame axis: the device's one run holds a level for each axis
    that varies -- a frame folder, a voltage folder in it -- each point
    holding what the rungs downstream take from it, computed on ITS frame's
    geometry; `status` counts the points with their axes, *k of N points
    done (F frames × V voltages)*."""
    from molbuilder.task import of as task_of
    from molbuilder.transport.compose import recorded_junction
    run = junction.from_pair
    label = task_of(run.bundle).label
    for f in range(_N_FRAMES):
        for v in _BIAS:
            p = _point(run, "device", v, frame=f)
            for suffix in (".TS.HSX", ".TSDE"):
                assert (p / f"{label}{suffix}").is_file(), (p, suffix)
    # Against frame 0's point at the same voltage, each frame's point moved
    # its atoms as the composed set's own frame moves them -- the deck's
    # atom order -- and by nothing else.
    composed = np.asarray(recorded_junction(run.bundle).structure.frames,
                          dtype=float)
    for v in _BIAS:
        at_0 = _the_geometry_it_ran(_point(run, "device", v, frame=0))
        for f in range(1, _N_FRAMES):
            moved = (_the_geometry_it_ran(_point(run, "device", v, frame=f))
                     - at_0)
            assert np.allclose(moved, composed[f] - composed[0],
                               atol=1e-4), (f, v)
            assert np.abs(moved).max() > 1e-3, (f, v)
    n = _N_FRAMES * len(_BIAS)
    _said(run, "status device",
          f"{n} of {n} points done ({_N_FRAMES} frames × "
          f"{len(_BIAS)} voltages)")


def test_each_frame_starts_from_the_seed_and_its_voltages_chain_in_it(
        junction):
    """§ 2a.9 *Both axes*: frames are independent -- each frame's first
    voltage starts from what the run gathered, the seed's density (its own
    `.gathered-from`, no `.continued-from`) -- and within a frame each next
    voltage starts from the converged point before it in THAT frame (its
    `.continued-from`)."""
    from molbuilder.runrecord import read_continued_from, read_gathered_from
    run = junction.from_pair
    for f in range(_N_FRAMES):
        first = _point(run, "device", _BIAS[0], frame=f)
        assert read_continued_from(first) is None, first
        assert any(str(src) == "01_seed/run-0"
                   for src, _fn in read_gathered_from(first)), first
        nxt = _point(run, "device", _BIAS[1], frame=f)
        assert str(read_continued_from(nxt)) == str(
            first.relative_to(run.bundle)), nxt


def test_the_leads_greens_functions_are_the_rounds_one_pair(junction):
    """§ 2a.11 *What a run's points share*: the device run keeps the leads'
    surface Green's function files in its own `tsgf/`, stamped the run's
    scratch; the walk runs round by round -- every frame's point at a
    voltage before the next voltage -- and empties the folder as each
    round begins and when it ends, saying what it removed in its log; the
    round's first point computed the pair and every later frame's point
    found and read it, as the engine says in its own output (*Using
    GF-file*); `status device` says the folder is empty, and the stage's
    line before a launch says the size from the leads' own orbital count.

    MUTATION THIS MUST FAIL AGAINST: the `GF` path left at the point or
    loose in the run (no file ever in `tsgf/`, nothing emptied); the frame
    loop outside (a v0.2 point before the last v0 point); the emptying
    skipped (the pair still in the folder at the end); `GF.ReUse` off (no
    *Using GF-file*); the estimate not reading the lead's run."""
    from molbuilder import calcdirs
    from molbuilder.jobset.naming import stage_home
    from molbuilder.parse import detect
    from molbuilder.runfiles import LAUNCH_DIR
    from molbuilder.runs import openable, run_of
    from molbuilder.task import of as task_of
    from molbuilder.transport.gf_files import status_line
    run = junction.from_pair
    task = task_of(run.bundle)
    launch = stage_home(run.bundle, task, "device").dir / LAUNCH_DIR
    folder = run.attempt("device") / "tsgf"
    assert folder.is_dir() and calcdirs.where(folder).what == calcdirs.SCRATCH
    # ...and the walk's machinery beside the runs is the stage's support,
    # never a point (`project-layout.md` § 1.4a, *Where am I*).
    assert calcdirs.where(launch).what == calcdirs.SUPPORT
    assert [p.name for p in folder.iterdir() if ".TSGF" in p.name] == []
    log = next(launch.glob("*.log")).read_text()
    lines = [ln.split("] ", 1)[1] for ln in log.splitlines() if "] [" not in ln
             and "] " in ln]
    starts = [ln.split("-> ", 1)[1].split(" starts")[0]
              for ln in lines if " starts" in ln and "-> " in ln]
    # THE ROUNDS: every frame at the first voltage, then every frame at the
    # next -- the frame loop inside.
    volts_of = lambda name: name.rsplit("/", 1)[1]
    assert starts and [volts_of(n) for n in starts] == sorted(
        [volts_of(n) for n in starts], key=lambda t: float(t[1:])), starts
    emptied = [ln for ln in lines if "tsgf/" in ln]
    assert len(emptied) == len(_BIAS) + 1, emptied
    assert emptied[0].endswith("tsgf/ empty"), emptied
    assert all(" emptied -- " in ln and ".TSGF" in ln for ln in emptied[1:]), emptied
    for f in range(_N_FRAMES):
        for v in _BIAS:
            p = _point(run, "device", v, frame=f)
            assert not [x.name for x in p.iterdir() if ".TSGF" in x.name], p
            output, trail = openable(p)
            assert output is not None, trail
            said = Path(output).read_text(errors="replace")
            assert ("Using GF-file" in said) == (f > 0), (f, v)
    _said(run, "status device", "tsgf/: empty")
    # BEFORE A LAUNCH, THE SIZE: from the leads' run outputs, read through
    # the registry as the line reads them, and the prepared decks.
    lead_out = run_of(run.attempt("electrode_L")).stdout
    n_orb = detect(str(lead_out)).parse(str(lead_out)).runtime_info["n_orbitals"]
    from molbuilder.calculation import open as open_calculation
    calc = open_calculation(run.bundle)
    device_job = calc.jobset.job("device")
    line = status_line(calc, "device",
                       stage_home(run.bundle, task, "device").dir, None,
                       device_job.scratch_dir)
    # A SIZE IN THE UNIT IT REACHES (`units.size_words`, the one spelling).
    import re
    assert line.startswith("tsgf/: one pair at a time, about ") and \
        f"({n_orb} orbitals × " in line and re.search(
            r"about [0-9.]+ (B|KB|MB|GB|TB) a lead at 0 V", line), line


def test_a_leads_used_atoms_is_a_setting_the_engine_read(junction):
    """`model/parse.md` § 5d.3: SIESTA looks `TS.Elec.L.UsedAtoms` up as it reads
    `%block TS.Elec.L`, and its log says so at column 0.  THE SILENT FAILURE: the
    line kept as a row of the block, and the key lost from the settings the engine
    read."""
    from molbuilder import runs
    from molbuilder.calculation import register_readers
    register_readers()
    record = runs.record_of(runs.run_of(_point(junction.from_pair, "device",
                                               _BIAS[0], frame=1)))
    read = {e["key"] for e in record["setup"]["engine_only"]}
    assert {"TS.Elec.L.UsedAtoms", "TS.Elec.R.UsedAtoms"} <= read, sorted(read)


def test_a_transmission_point_reads_the_device_at_its_frame_and_voltage(
        junction):
    """§ 2a.11: each transmission point gathers the device's Hamiltonian of
    the same frame and the same voltage, never another's."""
    from molbuilder.runrecord import read_gathered_from
    run = junction.from_pair
    for f in range(_N_FRAMES):
        for v in _BIAS:
            got = read_gathered_from(_point(run, "transmission", v, frame=f))
            hsx = [str(src) for src, fn in got if fn.endswith(".TS.HSX")]
            assert hsx == [str(_point(run, "device", v, frame=f)
                               .relative_to(run.bundle))], (f, v, got)


def test_a_points_run_panel_says_how_its_run_was_launched(junction):
    """`web/results.md` (the Run panel's *Computation*), `model/parse.md`
    § 5d.1b: a point of a run of points reads its run's launch record -- the
    ``run.json`` of the ``run-<n>`` folder above it -- as the run's state
    does; it is given no ``continued_from``, a walked point starting from
    the point before it -- and its deck's section lists what its run
    gathered, at ``run-<n>/`` where the points share it (§ 5d.1), as
    `status` states the run's gather.  The run's own folder holding the
    points is their container: no state of its own (`project-layout.md`
    § 1.4a).  THE SILENT FAILURES (the 2.40 review's BE2): every point's
    Computation section empty -- no mode, no launch time; a point saying it
    was given nothing but its own start; the run's folder given a state
    the status door never states.  MUTATIONS THIS MUST FAIL AGAINST: the
    deck's gather read in the point's folder alone (`record._deck`); a
    status asked of the run's folder (`runs.folder_answer`)."""
    from molbuilder import runs
    from molbuilder.calculation import register_readers
    register_readers()
    run = junction.from_pair
    gathered = set(stage_status(run.bundle, "device").gathered)
    assert gathered, "the device's run gathered nothing"
    for v in _BIAS:
        record = runs.record_of(runs.run_of(_point(run, "device", v,
                                                   frame=1)))
        launch = record["computation"]["launch"]
        assert launch["mode"] == "direct" and launch["launched_at"], launch
        assert "continued_from" not in launch, launch
        given = {g["said"] for g in record["deck"].get("gathered_from", ())}
        assert gathered <= given, (v, gathered - given)
    assert runs.folder_answer(run.attempt("device"))["status"] is None


def test_every_prep_log_at_the_root_is_said_as_molbuilders(junction):
    """`web/results.md` § 3b, `job-contracts.md` § 2.2: a file molbuilder
    writes is read back with its run's label -- at the calculation's root a
    lead's prep log on the lead's own stem -- and the folder's listing, the
    Results tab's folder answer, says each as the file card does.  THE
    SILENT FAILURE (the 2.40 review's BE5): the file card said each lead's
    log was not molbuilder's.  MUTATION THIS MUST FAIL AGAINST: the
    listing's row reading a file with the run's label alone
    (`runs.file_row`)."""
    from molbuilder.runs import about, folder_answer
    logs = sorted(junction.single.bundle.glob("*.pipeline.log"))
    assert any("electrode" in p.name for p in logs), logs
    assert all(about(p)["ours"] for p in logs), {
        p.name: about(p) for p in logs}
    listed = {f["name"]: f["about"] for f in
              folder_answer(junction.single.bundle)["files"]}
    assert all(listed[p.name] == about(p) for p in logs), {
        p.name: (listed[p.name], about(p)) for p in logs}


def test_a_frame_sets_record_has_a_point_per_frame_and_voltage(junction):
    """`engines/transport-results.md` § 5, the frame dimension: a frame set's record has a point per frame
    and voltage, each carrying its frame, its folder's tokens and its
    frame's `customized` rows whole -- what the cited set states for that
    frame -- and the I-V is per frame: each row tagged by the frame its
    point ran."""
    from molbuilder.transport.stages import Point
    rec = _record(junction.from_pair)
    cited = _the_set(junction)
    got = {(p["frame"], p["bias_v"]): p for p in rec["points"]}
    assert sorted(got) == [(f, v) for f in range(_N_FRAMES)
                           for v in _BIAS], sorted(got)
    for (f, v), p in got.items():
        assert p["tokens"] == Point(frame=f, volts=v).rel, p["tokens"]
        assert p["customized"] == cited.customized_rows(f), (f, p)
    iv = rec["iv"]
    assert list(zip(iv["frame"], iv["voltages_v"], iv["current_a"])) == [
        (p["frame"], p["bias_v"], p["current_a"]) for p in rec["points"]]


# --------------------------------------------------------------------- #
#  A run of points reports as one run (`run-reports.md` § 2.4, § 2.9)   #
# --------------------------------------------------------------------- #

#: A NUMBER IN A MESSAGE: a count, an index, a voltage or a value read off a
#: run, compared as a number; the words around them compared as they are.
_NUMBER = r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?"


def _same_words(said: str, want: str, rel: float = 1e-3) -> None:
    """``said`` is ``want`` -- its words exactly, each number within ``rel``
    of the one wanted: a conductance read off TBtrans's text files, on
    their printed energies, beside the record's, on the data file's full
    precision (`run-reports.md` § 2.9)."""
    import re
    shape = re.compile(_NUMBER)
    assert shape.sub("#", said) == shape.sub("#", want), (said, want)
    got = [float(x) for x in shape.findall(said)]
    assert got == pytest.approx([float(x) for x in shape.findall(want)],
                                rel=rel), (said, want)


def _run_index(run, stage: str, n: int):
    """The run's index and its rows by the one done rule, as the job read
    them (`runpoints`, `execution/runs-of-points.md` § 2.3, § 4)."""
    from molbuilder import runpoints as rp
    from molbuilder.jobset.naming import stage_home
    from molbuilder.task import of as task_of
    task = task_of(run.bundle)
    names = stage_home(run.bundle, task, stage).names
    folder = run.attempt(stage, n)
    index = rp.read_index(rp.index_path(folder, names))
    return index, rp.rows_of(index, folder)


def _round_said(rec, stage: str, volts: float, frames: int) -> str:
    """WHAT A ROUND'S MILESTONE SAYS, from the record: each frame's device
    point converged in its NEGF cycles, or its transmission's G/G0 =
    T(E_F) and the frames' average at the voltage (`run-reports.md`
    § 2.9)."""
    from molbuilder.structure import frame_words
    head = f"{volts:g} V"
    if stage == "device":
        device = next(x for x in rec["stages"] if x["stage"] == "device")
        cycles = {p["frame"]: p["negf"]["cycles"]
                  for p in device["by_point"] if p["bias_v"] == volts}
        said = [f"converged in {cycles[f]} NEGF iterations"
                for f in sorted(cycles, key=lambda f: f or 0)]
        if frames == 1:
            return f"{head}: {said[0]}"
        return f"{head} -- " + "; ".join(
            f"{frame_words(f, frames)}: {w}" for f, w in enumerate(said))
    g = {p["frame"]: p["conductance_g0"] for p in rec["points"]
         if p["bias_v"] == volts}
    if frames == 1:
        return f"{head} -- G/G0 {g[None]:.4g}"
    avg = next(e for e in rec["average"]["at"] if e["bias_v"] == volts)
    return (f"{head} -- G/G0: " + ", ".join(
        f"{frame_words(f, frames)} {g[f]:.4g}" for f in range(frames))
        + f"; the frames' average {avg['conductance_g0']:.4g}")


def _count(done: int, n: int, frames: int, failed: int = 0,
           not_run: int = 0, taken: int = 0) -> str:
    return (f"{done} of {n} points done"
            + (f", {taken} taken over" if taken else "")
            + (f", {failed} failed" if failed else "")
            + (f", {not_run} not run" if not_run else "")
            + f" ({frames} frame{'' if frames == 1 else 's'} × "
              f"{len(_BIAS)} voltages)")


@pytest.mark.parametrize("calc, stage, n, frames", [
    (None, "device", 1, 1),
    (None, "transmission", 0, 1),
    ("from_pair", "device", 0, _N_FRAMES),
    ("from_pair", "transmission", 0, _N_FRAMES),
], ids=["one structure's device, cold", "one structure's transmission",
        "a frame set's device", "a frame set's transmission"])
def test_a_run_of_points_reports_as_one_run(junction, calc, stage, n,
                                            frames):
    """`run-reports.md` § 2.4, § 2.9; `engines/transport.md` § 2a.11: a
    transport sweep's run sends one `start`, a `milestone` when a voltage is
    done at every frame -- the round -- and one `finish`: each point's
    monitor a member, sending neither of its own.  The round says each
    frame's point -- a device's NEGF iterations, a transmission's G/G0 and
    the frames' average -- as the record states them; the finish says the
    last round, and every message the run's count.  The silent failures: a
    `start` and a `finish` per point (six of each on a frame set), a
    round's numbers not the record's."""
    run = getattr(junction, calc) if calc else junction
    assert notified(run, stage, n) == ["start", "milestone", "finish"]
    rec = _record(run)
    total = frames * len(_BIAS)
    milestone, = told(run, "milestone", stage, n)
    _same_words(milestone.split(" | ")[0] + " | " + milestone.split(" | ")[1],
                f"running ({_round_said(rec, stage, _BIAS[0], frames)}) | "
                f"the run: {_count(frames, total, frames)}")
    finish, = told(run, "finish", stage, n)
    _same_words(finish.split(" | ")[0] + " | " + finish.split(" | ")[1],
                f"finished ({_round_said(rec, stage, _BIAS[1], frames)}) | "
                f"the run: {_count(total, total, frames)}")


def test_a_frame_sets_point_says_its_run_and_itself(junction):
    """`run-reports.md` § 2.8: a member monitor of a frame set's device
    point says its run's count and its own point from the run's index --
    in a transport sweep's word, *point* -- the pace over the points this
    run computed, none left once the walk ended, and the run's clock from
    its first point's start.  The silent failure: a point's card saying
    only its own SCF, nothing of the six."""
    import time
    from molbuilder.calcdirs import RunPlace
    from molbuilder.jobset.naming import stage_home
    from molbuilder.monitor import WatchedRun
    from molbuilder.runrecord import stamp_time
    from molbuilder.task import of as task_of
    run = junction.from_pair
    task = task_of(run.bundle)
    names = stage_home(run.bundle, task, "device").names
    folder = run.attempt("device")
    _index, rows = _run_index(run, "device", 0)
    me = rows[-1]
    watched = WatchedRun(names=names,
                         directory=RunPlace.of(folder).point(me["rel"]),
                         launched_in=folder)
    now = time.time()
    st = watched.read(now - 1.0, now)
    text = st.as_text()
    total = _N_FRAMES * len(_BIAS)
    assert st.run_words == _count(total, total, _N_FRAMES), text
    assert f"this point: {me['words']}" in text, text
    assert (st.units_done, st.units_left) == (total, 0), text
    assert "each point takes " in text and "this point " in text, text
    first = min(stamp_time(r["started"]).timestamp() for r in rows)
    assert abs(st.elapsed_s - (now - first)) < 1.0, (st.elapsed_s,
                                                      now - first)


def test_every_folder_of_a_device_run_reads_back_as_its_run_and_point(
        junction):
    """`execution/runs-of-points.md` § 2.4: the folder grammar's two halves
    are inverses -- of every point folder the run's places compose
    (`calcdirs.RunPlace`), the folder door (`calcdirs.where`) reads back
    the same run and the same point, and the walk's name for it, from the
    stage's folder, is that folder; the run's scratch reads as its run's
    scratch.  THE SILENT FAILURE: launch composing a point's folder one way
    while its report steps, finding their point by `where`, read another --
    the run's index never stamped, the run silent."""
    from molbuilder import calcdirs
    from molbuilder.jobset.model import JobSet
    run = junction.from_pair
    folder = run.attempt("device")
    index, _rows = _run_index(run, "device", 0)
    rels = [e["rel"] for e in index["points"]]
    assert len(rels) == _N_FRAMES * len(_BIAS), rels
    place = calcdirs.RunPlace.of(folder)
    for rel in rels:
        at = place.point(rel)
        w = calcdirs.where(at)
        assert (w.what, w.point, w.run_folder) == (
            calcdirs.POINT, rel, folder.resolve()), (rel, w)
        assert (place.stage_dir / place.walked(rel)).resolve() == at.resolve()
    scratch_dir = JobSet.of(run.bundle).job("device").scratch_dir
    assert scratch_dir, "the device rung declares its scratch folder"
    w = calcdirs.where(place.scratch(scratch_dir))
    assert (w.what, w.run_folder) == (calcdirs.SCRATCH, folder.resolve()), w


def test_a_device_launched_again_with_gather_takes_its_inputs_anew(junction):
    """`execution/job-system.md` § 5.4: launched again, a transport rung
    carries the inputs its last run was given; with ``--gather`` it takes
    them anew, from the runs its upstream stages have now -- here the seed
    and the leads, run again.  Each launched again warm, the device takes
    the same inputs both times (the leads'; its density is its own): first
    from the runs it had, then from the newest.

    THE SILENT FAILURE: the seed and leads run again (a setting changed, a
    tighter convergence) and the device, asked to gather, computes on the
    old inputs -- every number it prints plausible."""
    c = junction.gathered
    carried, gathered = c.took["carried"], c.took["gathered"]
    assert gathered and set(carried) == set(gathered), c.took
    assert not set(carried.values()) & c.upstream_newest, (
        c.took, c.upstream_newest)
    assert set(gathered.values()) <= c.upstream_newest, (
        c.took, c.upstream_newest)


def test_a_failed_point_is_said_once_per_reason_and_its_round_by_the_milestone(
        junction):
    """`run-reports.md` § 2.9: a transmission whose every point fails --
    TBtrans refusing its k-point grid -- says the first failure at once and
    no second of the same reason; a round whose points all ended is its
    milestone, each frame's point by its own word and why; the finish says
    the run failed, the first point short of done and how many, and the last
    round.
    `status` counts the points that failed beside those done.  And the
    first point says why it stopped in TBtrans's own words, with what they may
    mean (`engines/transport.md` § 6.3: *"When a run stops, the result says
    why in the engine's words -- a SIESTA or TBtrans `die` prints its
    reason, then *Stopping Program from Node*, and the reading pass keeps
    the reason -- and, where molbuilder knows the message, what it may
    mean: `status`, the Results tab and the transport record's failed
    points say it"*; its table's TBtrans row; 2.65.1: the engine's own
    words, shown by `status`).  The silent failures: a message per failed
    point, a round never said because no point of it was done, a run said
    finished; a point said failed with nothing of what TBtrans said."""
    c = junction.refused
    n = stage_status(c.bundle, "transmission").attempts[-1]
    index, rows = _run_index(c, "transmission", n)
    total = _N_FRAMES * len(_BIAS)
    assert not any(r["done"] for r in rows), rows
    assert len({r["why"] for r in rows}) == 1, rows
    # THE PREMISE: TBtrans stops at its start, every point's engine exiting
    # not 0 as its report step stamped it -- so the run's state, the status
    # door's rule (finished only when every point's run ended with exit 0),
    # is *failed*.  The COUNT'S *failed*: every point that ended without
    # being done.
    assert all(x["exit"] not in (0, "0") for x in index["points"]), (
        index["points"])
    # ...AND WHY EACH IS SHORT OF DONE, in the contract's words for a point
    # that did not run (`runs-of-points.md` § 4.2: "its exit ... *exit 1*"),
    # from the exit its own entry states.
    assert {r["why"] for r in rows} == {
        f"exit {x['exit']}" for x in index["points"]}, (rows, index["points"])
    failed = total
    assert notified(c, "transmission", n) == [
        "start", "part_failed", "milestone", "finish"]

    def round_said(volts):
        from molbuilder.structure import frame_words
        return (f"{volts:g} V -- G/G0: " + ", ".join(
            f"{frame_words(r['frame'], _N_FRAMES)} failed -- {r['why']}"
            for r in rows if r["bias_v"] == volts))
    said, = told(c, "part_failed", "transmission", n)
    assert said.startswith(
        f"running ({rows[0]['words']}: failed -- {rows[0]['why']}) | "
        f"the run: {_count(0, total, _N_FRAMES, failed=1)} |"), \
        said
    milestone, = told(c, "milestone", "transmission", n)
    assert milestone.startswith(
        f"running ({round_said(_BIAS[0])}) | the run: "
        f"{_count(0, total, _N_FRAMES, failed=_N_FRAMES)} |"), \
        milestone
    finish, = told(c, "finish", "transmission", n)
    assert finish.startswith(
        f"failed ({rows[0]['words']}: failed -- {rows[0]['why']}; "
        f"{total} of {total} points short of done; {round_said(_BIAS[1])}) | "
        f"the run: {_count(0, total, _N_FRAMES, failed=failed)} |"), finish
    status = c.said["status transmission"].output
    assert _count(0, total, _N_FRAMES, failed=failed) in status, status
    # WHY THE FIRST POINT STOPPED, as the status door reads its folder:
    # TBtrans's line and the table's meaning beside it -- and every other
    # one as the run's index keeps it (`execution/monitor-plugins.md` § 7).
    first, *others = stage_status(c.bundle, "transmission").points
    assert len(others) == total - 1, others
    said = (first["detail"] or "").lower()
    assert ("gamma calculation while you request transmission k-points"
            in said), first
    assert "what it may mean: " in said and (
        "leave tbt_k_grid blank or 1 1 1" in said), first
    assert [(p["state"], p["detail"]) for p in others] == [
        ("failed", r["why"]) for r in rows[1:]], others


def test_a_device_point_that_finishes_unconverged_is_walked_on_and_said_once(
        junction):
    """`engines/transport.md` § 2a.9: a voltage that does not FINISH ends
    its frame's chain -- one that finishes unconverged (`SCF.MustConverge`
    false) hands its state on, though it is not done, and the walk goes on.
    `run-reports.md` § 2.9: the report asks the walk's own question, so the
    run sends one `finish`, after its last point, stating the run as the
    status door does -- finished, every point's run finished, converged or
    not -- with the first point not done and why, and the last round.  The
    silent failures: a failed `finish` while the walk still computes, then a
    second; a run said failed that `status` says finished; the run's own
    row on the Results ladder saying nothing of what its stage row says it
    converged (`job-system.md`, rule 4: one door)."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.runstatus import every_run
    c = junction.unconverged
    device = stage_status(c.bundle, "device")
    n = device.attempts[-1]
    _index, rows = _run_index(c, "device", n)
    assert rows[0]["why"] == "finished, not converged (SCF NO)", rows
    own = [r["converged"] for r in every_run(open_calculation(c.bundle),
                                             device)
           if r["run"] == device.attempt and r["frame"] is None
           and r["bias_v"] is None]
    assert (device.converged, own) == ("SCF NO", ["SCF NO"]), own
    assert all(r["ended"] and r["state"] == "finished" for r in rows), rows
    assert notified(c, "device", n) == ["start", "milestone", "finish"]
    left = [r for r in rows if not r["done"]]
    finish, = told(c, "finish", "device", n)
    assert finish.startswith(
        f"{device.state} ({rows[0]['words']}: not done -- {rows[0]['why']}"
        + (f"; {len(left)} of {len(rows)} points not done" if len(left) > 1
           else "") + f"; {_BIAS[1]:g} V: "), (finish, device.state)
    assert device.state == "finished", device.detail


def test_a_voltage_that_does_not_finish_ends_its_frame_and_the_run_once(
        junction):
    """`engines/transport.md` § 2a.9, § 2a.11: a voltage that does not
    finish -- its SCF stopped unconverged, as SIESTA stops it -- ends its
    frame's chain, and the walk never runs the next voltage.
    `run-reports.md` § 2.9: the run's `finish` comes after the point that
    ended the chain, the run failed; the voltage never run is said so,
    where its chain ended, and counted *not run* -- never failed, it did not
    run (`execution/runs-of-points.md` § 1.3) -- as `status` counts it.
    And the voltage that stopped says why in SIESTA's own words, as `status`
    reads it (`model/parse.md` § 2b, the run's `error_message`: *"the
    `SCF_NOT_CONV:` line when it came before the stop -- it names the
    cause"*; `engines/transport.md` § 6.3; 2.65.1).  The silent failures: a
    finish that never comes, waiting on a point the walk will not run; a
    count that disagrees with `status`; a point said failed with nothing of
    why SIESTA stopped it."""
    c = junction.aborted
    device = stage_status(c.bundle, "device")
    n = device.attempts[-1]
    index, rows = _run_index(c, "device", n)
    first, then = rows
    assert first["ended"] and first["state"] == "failed", first
    # WHY, in the contract's words for a point that did not run
    # (`runs-of-points.md` § 4.2: "its exit ... *exit 1*"), from the exit
    # its own entry states.
    ran, = [x for x in index["points"] if x.get("exit") is not None]
    assert first["why"] == f"exit {ran['exit']}", (first, ran)
    assert then["not_run"] == (f"it builds on {first['words']}, which "
                               f"failed"), then
    assert notified(c, "device", n) == ["start", "finish"]
    finish, = told(c, "finish", "device", n)
    count = _count(0, 2, 1, failed=1, not_run=1)
    assert finish.startswith(
        f"failed ({first['words']}: failed -- {first['why']}; 2 of 2 "
        f"points short of done; {_BIAS[0]:g} V: failed -- {first['why']}) | "
        f"the run: {count} |"), finish
    assert device.state == "failed" and count in device.detail, (
        device.state, device.detail)
    stopped = point_row(device, _BIAS[0])["detail"] or ""
    assert "SCF_NOT_CONV:" in stopped and "(required)" in stopped, stopped


def test_a_pole_energy_too_small_is_said_written_and_stopped_by_transiesta(
        junction):
    """`engines/transport.md` § 6.1c: a stated pole energy that gives fewer
    than 20 poles at the run's temperature is said before the queue wait, as
    information on the energy, "with the least energy that gives twenty" --
    20 pi kT, the count being int(E / (pi kT)) -- never refused, the stop is
    TranSIESTA's (the user, 2026-11-02) -- written as stated, and when
    TranSIESTA stops, the run keeps TranSIESTA's own words, shown by
    `status`.

    THE SILENT FAILURES: prep refusing what the person stated, or quietly
    writing another energy; the point failing with nothing of why
    TranSIESTA stopped it."""
    import math
    from molbuilder.jobset.naming import stage_home
    from molbuilder.parse.fdf import fdf_key, read_deck, read_fdf
    from molbuilder.task import of as task_of
    from molbuilder.transport.stages import Point
    from molbuilder.units import ENERGY_EV
    c = junction.few_poles
    prep = c.said["prep device"]
    assert prep.exit_code == 0, prep.output
    device = stage_status(c.bundle, "device")
    names = stage_home(c.bundle, task_of(c.bundle), "device").names
    point = (c.attempt("device", device.attempts[-1])
             / Point(frame=None, volts=_BIAS[0]).rel)
    scalars, _blocks = read_fdf(read_deck(point / names.name(".fdf")))
    energy, unit = scalars[fdf_key("TS.Contours.Eq.Pole")]
    assert (float(energy), unit.lower()) == (1.5, "ev"), (energy, unit)
    # SAID AT PREP, as information on the energy, with the least energy
    # that gives twenty at the temperature the deck states -- the count
    # being int(E / (pi kT)): the energy said gives twenty, and a
    # hundredth of an eV less would not.
    import re
    t, t_unit = scalars[fdf_key("ElectronicTemperature")][:2]
    pi_kt = math.pi * float(t) * ENERGY_EV[t_unit.lower()]
    said = [ln for ln in prep.output.splitlines()
            if ln.startswith("info [config.negf_eq_pole_ev]:")]
    assert len(said) == 1, prep.output
    least = float(re.search(r"the least energy is ([0-9.]+) eV",
                            said[0]).group(1))
    assert int(least / pi_kt) >= 20 > int(round(least - 0.01, 2) / pi_kt), (
        least, pi_kt, said[0])
    assert device.state == "failed", (device.state, device.detail)
    stopped = point_row(device, _BIAS[0])["detail"] or ""
    assert stopped.startswith("stopped before its end: ") and (
        "The continued fraction method requires at least 20 poles"
        in stopped), stopped


def test_a_point_the_ended_walk_never_reached_reads_not_run_everywhere(
        junction, tmp_path):
    """`engines/transport.md` § 2a.11: a point the ended walk never reached
    is *not run* (`continuation.never_reached`) -- never one still to come,
    and never *failed*: it did not run (`execution/runs-of-points.md`
    § 1.3) -- as `status` states it, so the record's point (the Results
    tab's), the data file's device state, the Results tab's folder answer
    and the run's state each say it, every one asking the status rows.  The
    device whose first voltage did not finish: its second, never run.  THE
    SILENT FAILURES: the page, the data file and the folder calling the
    point pending, or failed, while `status` counts it not run.  MUTATIONS THIS MUST FAIL
    AGAINST: the record's point state the run door's own read as failed
    (`runs._as_a_point` answering ``st``, `record._rung_points`).  The
    point's own folder says *not run* in the definition's words -- read off
    the folder alone (`runs.concluded`); why the walk passed it by is its
    run's rows' (`continuation.never_reached`)."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.runstatus import run_answer
    from molbuilder.runpoints import NOT_STARTED
    from molbuilder.runs import folder_answer
    from molbuilder.transport.datafile import read_data_file
    from molbuilder.transport.export import export
    from molbuilder.transport.record import collect_record
    c = junction.aborted
    device = stage_status(c.bundle, "device")
    never = point_row(device, _BIAS[1])
    # WHY IT NEVER RAN, as the job said it in the run's index -- one
    # sentence on both sides (`execution/runs-of-points.md` § 4.5).
    _index, (first, then) = _run_index(c, "device", device.attempts[-1])
    said = then["not_run"]
    assert said == f"it builds on {first['words']}, which failed", said
    assert (never["state"], never["done"], never["why"]) == (
        "not run", False, said), device.points
    folder = c.bundle / device.dir / never["folder"]
    calc = open_calculation(c.bundle)
    by = next(s for s in collect_record(calc, partial=True)["stages"]
              if s["stage"] == "device")["by_point"]
    at = next(p for p in by if p["bias_v"] == _BIAS[1])
    assert (at["state"], at["detail"]) == ("not run", said), at
    got = export(calc, "netcdf")
    (tmp_path / got.name).write_bytes(got.files[got.name])
    from molbuilder.task import bias_token
    G = read_data_file(tmp_path / got.name)["groups"]
    D = G[f"points/{bias_token(_BIAS[1])}/device"]["variables"]
    assert (str(D["state"]["data"]), str(D["detail"]["data"])) == (
        "not run", said), D["state"]
    status = folder_answer(folder)["status"]
    assert (status["state"], status["detail"]) == ("not run",
                                                   NOT_STARTED), status
    assert run_answer(folder)["state"] == "not run", run_answer(folder)


def test_a_stopped_walk_says_no_finish_and_its_warm_launch_one(junction):
    """`run-reports.md` § 2.4: a device walk stopped after its first point
    sends its `start`, and no `finish` -- the run door reads it failed; the
    walk launched again warm is a run of its own: its `start`, the point it
    takes over listed as taken over in its index, and its `finish` saying
    the round it walked.  The silent failures: a stopped walk said
    finished, a taken-over point said not done."""
    c = junction.walk_stopped
    ended = junction.walk_ended
    stopped = ended.attempts[-1]
    said = notified(c, "device", stopped)
    assert said[0] == "start" and "finish" not in said, said
    assert set(said) <= {"start", "milestone"}, said
    assert ended.state == "failed", (ended.state, ended.detail)
    warm = stage_status(c.bundle, "device").attempts[-1]
    assert notified(c, "device", warm) == ["start", "finish"]
    _index, rows = _run_index(c, "device", warm)
    assert [(r["bias_v"], r["done"], bool(r["taken_from"]))
            for r in rows] == [(_BIAS[0], True, True),
                               (_BIAS[1], True, False)], rows
    finish, = told(c, "finish", "device", warm)
    assert finish.startswith(f"finished ({_BIAS[1]:g} V: converged in "), \
        finish
    assert f"| the run: {_count(2, 2, 1, taken=1)} |" in finish, finish


def _frame_curves(run, label, volts):
    """Each frame's T(E) at ``volts``, read from the transmission TBtrans
    wrote at that frame's point, through its parser -- its energies at the
    full precision of the point's `.TBT.nc`, which the `.TBT.AVTRANS` prints
    to five decimals (`engines/transport-results.md` § 6, *the data file*)."""
    from molbuilder.parse.engines.tbtrans_nc import point_averages
    from molbuilder.transport.transiesta import LEAD_NAMES, LEAD_PAIR
    curves = []
    for f in range(_N_FRAMES):
        point = _point(run, "transmission", volts, frame=f)
        got = point_averages(point, label, pair=LEAD_PAIR,
                             leads=tuple(LEAD_NAMES))["unpolarized"]
        energies = got["energy_ev"]
        curves.append(np.asarray(got["transmission"], dtype=float))
    return np.asarray(energies, dtype=float), curves


def test_the_frames_average_is_every_frames_curve_at_its_stated_weight(
        junction):
    """`engines/transport-results.md` § 5, `science/vibrational-averaging.md` § 5.2: at each voltage
    the record's average is the sum over every frame of its T(E) -- read
    from the transmission TBtrans wrote at that frame's point -- at the
    weight the frame states; its change is from frame 0's; at E_F the
    averaged conductance beside frame 0's and the change in per cent.  The
    weights with their sum and tolerance and transport's own five
    assumptions are stated beside the numbers, and the frame set it is
    taken over is cited: the pair, its files' sha256, its rows as
    written."""
    from molbuilder.frame_average import ASSUMPTIONS
    from molbuilder.task import of as task_of
    run = junction.from_pair
    label = task_of(run.bundle).label
    avg = _record(run)["average"]
    assert avg["frames"] == _N_FRAMES
    assert set(avg) == {"frames", "weights", "weight_sum", "tolerance",
                        "warnings", "assumptions", "why", "at"}, set(avg)
    assert avg["warnings"] == []
    assert avg["weights"] == pytest.approx(list(_WEIGHTS), rel=1e-12)
    assert avg["tolerance"] == 1e-6
    assert abs(avg["weight_sum"] - 1.0) <= avg["tolerance"]
    assert avg["why"] is None and avg["assumptions"] == list(ASSUMPTIONS)
    # THE FRAME SET THE AVERAGE IS TAKEN OVER, cited: the pair and its
    # sha256, its rows as written with their meanings -- the cited pair's
    # own, read back; its maker's info and channels are the pair's.
    from molbuilder.persist import sha256_of
    from molbuilder.sidecars.molstruct import sidecar_path_for
    cited, path = _the_set(junction), junction.tree / junction.frame_set
    assert _record(run)["frame_set"] == {
        "citation": junction.frame_set,
        "files": {p.name: sha256_of(p)
                  for p in (path, sidecar_path_for(path))},
        "rows": cited.customized_rows()}
    # ...and `summarize` prints the set's rows as written, a whole number
    # whole, no unit where it is the dimensionless one or the name carries
    # it (`engines/transport-tab.md` § 2).
    _said(run, "summarize", "  the frame set's rows, as written:",
          "    sampling_nodes 3", f"    temperature_k {_TEMPERATURE_K:g}\n")
    assert [e["bias_v"] for e in avg["at"]] == list(_BIAS)
    for e in avg["at"]:
        assert e["waits_for"] == [] and e["why"] is None, e
        energies, curves = _frame_curves(run, label, e["bias_v"])
        expect = sum(w * c for w, c in zip(_WEIGHTS, curves))
        assert np.allclose(e["transmission"], expect, rtol=1e-12, atol=0)
        assert np.allclose(e["delta_transmission"], expect - curves[0],
                           rtol=1e-9, atol=1e-15)
        g = [float(np.interp(0.0, energies, c)) for c in curves]
        g_avg = sum(w * x for w, x in zip(_WEIGHTS, g))
        assert e["conductance_g0"] == pytest.approx(g_avg, rel=1e-12)
        assert e["base_conductance_g0"] == pytest.approx(g[0], rel=1e-12)
        assert e["conductance_change_percent"] == pytest.approx(
            100.0 * (g_avg - g[0]) / g[0], rel=1e-6, abs=1e-12)


def test_the_data_file_holds_every_point_beside_its_frames_definition(
        junction):
    """`engines/transport-results.md` § 6, *the data file* -- *The calculation as groups*:
    `<label>.transport.nc`, read through its door, holds the junction whole
    in `/structure` -- each frame's weight, the set's rows whole in its
    structure (`postprocess.frame_rows`), every atom's element, coordinates,
    region and labels in the user order, the cited set's
    (`model/atom-index.md` § 4.2, I1), the cell and its periodicity -- each
    stage in `/stages/<stage>`, each point in `/points/<frame>/<voltage>` with
    its device run, and `/summary` across the points: T(E) TBtrans's own,
    the device's facts, the I-V and the frames' average each at its own
    point as the record states them, **the summary's value and the point's
    one number**; each run's engine version; which atoms a point's DOS
    covers; in every group every axis a coordinate of its own name and the
    labels of its points beside it -- every variable says what it is, which
    the one writer holds (`ncdata.check_said`); and a calculation of one
    structure has the same groups, its points named by voltage alone.

    THE SILENT FAILURES: a value written at another point's cell or group,
    the summary and a point disagreeing, or a variable that does not say
    what it is -- a script reading the file takes another point's numbers,
    with nothing in the file to tell it; and a junction whose cell, regions
    or engine are not in the file (the user, 2026-11-16)."""
    from molbuilder.postprocess import frame_rows
    from molbuilder.task import bias_token, of as task_of
    from molbuilder.transport.compose import recorded_junction
    from molbuilder.transport.datafile import data_file_path, read_data_file
    from molbuilder.transport.record import device_regions
    run = junction.from_pair
    label = task_of(run.bundle).label
    got = read_data_file(data_file_path(run.bundle, label))
    G = got["groups"]

    def V(group):
        return {k: v["data"] for k, v in G[group]["variables"].items()}
    S, J = V("summary"), V("structure")

    def at(f, v):
        return f"points/f{f:03d}/{bias_token(v)}"
    assert list(S["frame"]) == list(range(_N_FRAMES))
    # THE ONE SPIN CHANNEL OF A JUNCTION THAT IS NOT SPIN-POLARIZED, as every
    # data file names it (`model/datafiles.md` § 2a), and what the energies
    # are measured from.
    assert list(S["spin"]) == ["unpolarized"], S["spin"]
    assert got["attrs"]["energies_relative_to_fermi_level"] == 1
    assert list(J["frame_token"]) == [f"f{f:03d}" for f in range(_N_FRAMES)]
    assert list(S["bias_v"]) == list(_BIAS)
    assert list(S["iv_bias_v"]) == list(_BIAS)
    for b, v in enumerate(_BIAS):
        energies, curves = _frame_curves(run, label, v)
        assert np.array_equal(S["energy_ev"], energies)
        for f in range(_N_FRAMES):
            P = V(at(f, v))
            assert S["done"][f, b] == 1 and P["done"] == 1
            assert (int(P["frame"]), float(P["bias_v"])) == (f, v)
            assert np.array_equal(P["energy_ev"], energies)
            assert np.array_equal(S["transmission"][f, b], curves[f])
            # ONE COMPOSITION: the point's own and the summary's.
            for name in ("transmission", "conductance_g0", "current_a"):
                assert np.array_equal(P[name], S[name][f, b],
                                      equal_nan=True), (name, f, v)
        assert np.allclose(S["average_transmission"][b],
                           sum(w * c for w, c in zip(_WEIGHTS, curves)),
                           rtol=1e-12, atol=0)
    cited = _the_set(junction)
    # EACH FRAME'S WEIGHT, the one row transport reads, beside `frame`; the
    # set's rows whole in the junction's structure, read through its door
    # -- never a second copy (@14).
    assert list(J["weight"]) == pytest.approx(list(_WEIGHTS), rel=1e-12)
    assert np.array_equal(S["weight"], J["weight"])
    rows = frame_rows(data_file_path(run.bundle, label))
    assert list(rows.structure) == cited.customized_rows()
    assert [list(f) for f in rows.frames] == [
        cited.customized_rows(f) for f in range(_N_FRAMES)]
    assert not {"frame_rows", "q_amu12_ang", "displacement_ang",
                "frequency_cm1"} & (set(J) | set(S)), sorted(J)
    assert list(J["atom"]) == list(range(cited.n_atoms))
    assert list(J["element"]) == cited.chemical_symbols()
    # NO MASSES: transport uses none; the set's are its structure's.
    assert np.isnan(np.asarray(J["mass_amu"], dtype=float)).all()
    assert np.array_equal(J["position_ang"],
                          np.asarray(cited.frames, dtype=float))
    # THE JUNCTION WHOLE: its cell and periodicity, each atom's region and
    # every label it carries, as the composed junction states them.
    composed = recorded_junction(run.bundle).structure.restored()
    assert np.array_equal(J["cell_ang"], np.asarray(composed.cell, float))
    assert list(J["axis_kind"]) == list(composed.axis_kind)
    regions = device_regions(composed)
    assert regions and set(regions) == {"L-electrode", "bridge",
                                        "R-electrode"}, regions
    for a in range(cited.n_atoms):
        want = next((n for n, m in regions.items() if a in m), "")
        assert J["atom_region"][a] == want, a
    # EVERY LABEL, in the structure whole -- never a second encoding; as a
    # result file embeds a structure, the view's own mark left out
    # (`model/structure.md` § 2.2: `to_dict(view=False)`).
    from molbuilder.ncdata import json_attr, unjson_attr
    stated = G["structure"]["attrs"]["structure_json"]
    assert stated == unjson_attr(json_attr(composed.to_dict(view=False))), (
        "the structure is not the junction as a result file states one")
    assert [a for a, h in enumerate(J["held"]) if h == 1] == sorted(
        composed.label(FROZEN_LABEL) or ()), J["held"]
    # EACH VALUE PLACED BY ITS OWN POINT, as the record states it: the
    # device's facts, the I-V, the averaged conductance.
    rec = _record(run)
    device = next(s for s in rec["stages"] if s["stage"] == "device")
    for p in device["by_point"]:
        f, b = p["frame"], list(_BIAS).index(p["bias_v"])
        D = V(at(f, p["bias_v"]) + "/device")
        assert D["fermi_level_ev"] == p["negf"]["ef"] == S["device_fermi_level_ev"][f, b]
        # ITS ENERGY AND UNCONSERVED CHARGE BY THEIR NAMES (§ 9.1), the
        # record's beside them.
        assert D["total_energy_ev"] == p["negf"]["energy"]
        assert S["device_dq_e"][f, b] == p["negf"]["dq"]
        assert D["vha_ev"] == p["negf"]["vha_ev"] == S["device_vha_ev"][f, b]
    for f, v, i in zip(rec["iv"]["frame"], rec["iv"]["voltages_v"],
                       rec["iv"]["current_a"]):
        assert S["iv_current_a"][f, list(_BIAS).index(v)] == i, (f, v)
    for e in rec["average"]["at"]:
        assert S["average_conductance_g0"][list(_BIAS).index(e["bias_v"])] \
            == e["conductance_g0"], e["bias_v"]
    # EACH RUN'S ENGINE, as its output states it, and the file's source.
    for s_ in rec["stages"]:
        if s_["stage"] in ("seed", "electrode_L", "electrode_R"):
            stated = G[f"stages/{s_['stage']}"]["attrs"]["engine_version"]
            assert stated and stated == s_["engine_version"], s_["stage"]
    for p in rec["points"]:
        g = G[at(p["frame"], p["bias_v"])]
        assert g["attrs"]["engine_version"] == p["engine_version"] != "", p
    assert f"SIESTA {rec['points'][0]['engine_version']}" in \
        got["attrs"]["source"], got["attrs"]["source"]
    # WHICH ATOMS A POINT'S DOS COVERS -- its kept reading's, in the user
    # order -- and the regions summed over exactly those.
    for p in rec["points"]:
        covered = p["dos"]["device_atoms"]
        assert covered, p["point"]
        flags = V(at(p["frame"], p["bias_v"]))["dos_atom"]
        assert [a for a in range(cited.n_atoms) if flags[a] == 1] == covered
    # IN EVERY GROUP, EVERY AXIS A COORDINATE OF ITS OWN NAME, and the
    # labels of an axis's points named as its coordinates (CF
    # `coordinates`), there too.
    for path, g in G.items():
        for d in {d for v in g["variables"].values() for d in v["dims"]}:
            assert g["variables"][d]["dims"] == (d,), (path, d)
    frame_labels = {"frame_token", "weight"}
    attrs_of = {k: v["attrs"] for k, v in G["summary"]["variables"].items()}
    assert set(attrs_of["transmission"]["coordinates"].split()) \
        == frame_labels
    at_structure = {k: v["attrs"]
                    for k, v in G["structure"]["variables"].items()}
    assert set(at_structure["position_ang"]["coordinates"].split()) \
        == frame_labels | {"element", "atom_region",
                           "user_atom_index", "engine_atom_index"}
    one = read_data_file(data_file_path(junction.bundle, "T"))["groups"]
    assert one["summary"]["variables"]["transmission"]["data"].shape[:2] \
        == (1, len(_BIAS))
    assert {k for k in one if k.startswith("points/")} == {
        f"points/{bias_token(v)}" for v in _BIAS} | {
        f"points/{bias_token(v)}/device" for v in _BIAS}


def test_the_frames_are_reaveraged_at_another_state(junction):
    """`engines/vibration-frames.md` § 7, `science/vibrational-averaging.md`
    § 5.4: the frame-set calculation's data file, re-averaged by
    `molbuilder.postprocess.reaveraged` -- the toolkit's weights for the
    set's rows (`postprocess.frame_rows`) at transport's averaging door.  At
    the set's own state -- its temperature taken from its own row, said --
    the weights are the set's own and the average the record's, the data
    file's own; at a thermal chain twice the set's temperature -- a wider
    bell curve --
    the weights reproduce its spread and three frames are said blind to its
    shape, the share of it beyond the outermost frames said; a calculation of
    one structure refused, having no rows to weight.  The silent failures:
    a re-averaging that reads another variable or axis than the record
    averaged, or one that answers past the frames unsaid."""
    from molbuilder.postprocess import frame_rows, reaveraged, states
    from molbuilder.task import of as task_of
    from molbuilder.transport.datafile import data_file_path, read_data_file
    run = junction.from_pair
    path = data_file_path(run.bundle, task_of(run.bundle).label)
    S = {k: v["data"] for k, v in
         read_data_file(path)["groups"]["summary"]["variables"].items()}
    rows = frame_rows(path)
    own = reaveraged(path, states.thermal())
    assert list(own["weights"].weights) == pytest.approx(list(_WEIGHTS),
                                                         rel=1e-9)
    assert own["bias_v"] == list(_BIAS)
    assert np.allclose(own["transmission"], S["average_transmission"],
                       rtol=1e-9, atol=0, equal_nan=True)
    assert np.allclose(own["conductance_g0"], S["average_conductance_g0"],
                       rtol=1e-9, atol=0, equal_nan=True)
    # THE SET'S OWN RULE, exact to degree 2m - 1: the open start's
    # temperature taken from the set's row, named with the state it was
    # taken for (§ 7's words), and nothing else -- every point is done, so
    # the average adds nothing either.
    assert own["weights"].exact_to_degree == 2 * _N_FRAMES - 1
    assert len(own["said"]) == 1, own["said"]
    assert own["said"][0].startswith(
        f"the set's temperature, {_TEMPERATURE_K:g} K (its temperature_k "
        f"row)") and f"thermal at {_TEMPERATURE_K:g} K (" in own["said"][0], \
        own["said"]
    q_zp = float(rows.value("zero_point_amplitude_amu12_ang"))
    nu = float(rows.value("frequency_cm1"))
    hot = reaveraged(path, states.thermal(temperature_k=2.0 * _TEMPERATURE_K))
    q = np.asarray([rows.value("q_amu12_ang", f) for f in range(_N_FRAMES)])
    w = np.asarray(hot["weights"].weights)
    # BOSE AND EINSTEIN'S SPREAD at twice the temperature, by CODATA
    from scipy import constants as codata
    n_hot = 1.0 / np.expm1(codata.h * codata.c * nu * 100.0
                           / (codata.k * 2.0 * _TEMPERATURE_K))
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    assert float((w * q ** 2).sum()) == pytest.approx(
        (2.0 * n_hot + 1.0) * q_zp ** 2, rel=1e-6)
    assert any("blind to the state's shape" in s for s in hot["said"])
    assert hot["weights"].beyond > 0.0
    assert any("beyond the outermost frames" in s for s in hot["said"])
    with pytest.raises(ValueError,
                       match="no frame set's rows -- one structure"):
        reaveraged(data_file_path(junction.bundle, "T"),
                   states.thermal(temperature_k=_TEMPERATURE_K))
    # TRANSPORT'S OWN DOOR takes any numbers, one per frame, frame 0 first,
    # summing to 1, and refuses another count or sum by name.
    from molbuilder.frame_average import AverageError, averaged_at
    again = averaged_at(path, np.asarray(_WEIGHTS, dtype=np.float32))
    assert np.allclose(again["conductance_g0"], S["average_conductance_g0"],
                       rtol=1e-6, atol=0, equal_nan=True)
    with pytest.raises(AverageError, match="one finite number per frame"):
        averaged_at(path, list(_WEIGHTS)[:-1])
    with pytest.raises(AverageError,
                       match="the frames' weights sum to 1.5, not 1 within "
                             "1e-06"):
        averaged_at(path, [0.5, 0.5, 0.5])
    # WHAT THE NUMBERS ASSUME stands beside them: transport's own, then the
    # set's own row (science § 7, "never dropped").
    from molbuilder.frame_average import ASSUMPTIONS
    assert again["assumptions"] == list(ASSUMPTIONS)
    assert own["assumptions"] == [
        *ASSUMPTIONS, f"the set's own, for the state it was written for: "
                      f"{rows.value('assumptions')}"], own["assumptions"]


def test_a_persons_own_weights_average_each_frames_results(junction):
    """`engines/transport-results.md` § 5, `engines/transport-postprocessing.md`
    § 3.2 (the user, 2026-11-26: "api should allow user to take results from
    individual frames and assign its own weight as a post-processing and
    analysis"): each frame's results, read from the data file one per
    frame, averaged at weights a person gives by `postprocess.averaged_at`
    -- at each voltage the sum of the frames' own conductances at those
    weights, nothing written.  The silent failure: a person's weights put
    on another frame than the one they name, or the record's weights used
    instead."""
    from molbuilder.postprocess import averaged_at
    from molbuilder.task import of as task_of
    from molbuilder.transport.datafile import data_file_path, read_data_file
    run = junction.from_pair
    path = data_file_path(run.bundle, task_of(run.bundle).label)
    before = path.read_bytes()
    g = np.asarray(read_data_file(path)["groups"]["summary"]["variables"][
        "conductance_g0"]["data"], dtype=float)
    mine = averaged_at(path, [0.0, 0.5, 0.5])
    assert np.allclose(mine["conductance_g0"], 0.5 * g[1] + 0.5 * g[2],
                       rtol=1e-12, atol=0, equal_nan=True)
    assert path.read_bytes() == before


def test_a_frame_set_cited_without_its_weights_is_refused_and_assigned(
        junction, tmp_path):
    """`engines/transport.md` § 3.1, `model/structure.md` § 2.2f (the user,
    2026-11-26: "weight is explicitly calculated and saved with multiframe
    data, and is required, and will be checked for normalization"; "if
    there is no weight then the user need to call a function to assign
    equal weight"): the road's frame set, its weights taken out, is refused
    as a citation by name -- the frames' weights named and the way on, the
    weights assigned; its weights made off 1, refused the same; given equal
    weights by `postprocess.equal_weights`, cited -- 1/3 on every frame,
    frame 0 included.  The silent failures: frames averaged at weights
    nobody stated, or at weights that do not sum to 1."""
    from molbuilder.postprocess import equal_weights
    from molbuilder.transport.compose import ComposeError, classify_citation
    from molbuilder.workingcopy_structure import StructureCodec
    frames = StructureCodec().load(junction.tree / "P/structure/frames.xyz",
                                   frames=True)
    # THE SAME FRAMES STATING NO ROWS: no frame states a weight.
    stripped = frames.replace(customized=None)
    bare = StructureCodec().write(stripped, tmp_path / "bare.xyz")
    with pytest.raises(ComposeError, match=(
            "bare.xyz is a frame set whose weights break the rule: no frame "
            "states a weight: every frame's weight is required, their sum 1 "
            "-- assign them: postprocess.with_weights")):
        classify_citation(bare)
    off = StructureCodec().write(_weights_as_given(stripped, [0.5] * 3),
                                 tmp_path / "off.xyz")
    with pytest.raises(ComposeError, match="the frames' weights sum to 1.5, "
                                           "not 1 within 1e-06"):
        classify_citation(off)
    equal = equal_weights(stripped)
    cited = classify_citation(StructureCodec().write(equal,
                                                     tmp_path / "equal.xyz"))
    assert cited.n_frames == stripped.n_frames == 3
    from molbuilder.frameset import read
    assert read(cited.structure).weights == pytest.approx((1 / 3,) * 3)


def _weights_as_given(structure, weights):
    """``structure`` with each frame's weight row set as given, past the
    rule -- as a person's own script writes rows, `Structure.set_customized`
    -- for the citation to refuse."""
    out = structure.copy()
    for f, w in enumerate(weights):
        out.set_customized("weight", w, unit="1", frame=f)
    return out


def test_the_data_file_holds_every_runs_convergence_on_its_grid(junction):
    """`engines/transport-results.md` § 6, *the data file*: every run's convergence on the grid it
    varies over -- each device point's SCF history in its own (frame,
    voltage) cell on the `scf_cycle` axis, the cycles past its last the fill
    value; the once-run rungs on the `rung` axis; each point's state; the
    NEGF charges by TranSIESTA's own columns; the leads compared -- each as
    the record it is composed from states it.  THE SILENT FAILURE: a point's
    SCF history filed in another point's cell, or its unused cycles read as
    values, so a person judges one voltage's convergence by another's."""
    from molbuilder.task import of as task_of
    from molbuilder.transport.datafile import data_file_path, read_data_file
    run = junction.from_pair
    label = task_of(run.bundle).label
    from molbuilder.task import bias_token
    G = read_data_file(data_file_path(run.bundle, label))["groups"]

    def V(group):
        return {k: v["data"] for k, v in G[group]["variables"].items()}

    def device_of(f, v):
        return V(f"points/f{f:03d}/{bias_token(v)}/device")
    rec = _record(run)
    by = {s["stage"]: s for s in rec["stages"]}
    for p in by["device"]["by_point"]:
        cell = (p["frame"], p["bias_v"])
        D = device_of(*cell)
        rows = p["scf"]
        assert rows and D["scf_cycles"] == len(rows), cell
        assert list(D["scf_ddmax"][:len(rows)]) == [
            r["dDmax"] for r in rows], cell
        assert list(D["scf_phase"][:len(rows)]) == [
            r["phase"] for r in rows], cell
        assert np.isnan(D["scf_ddmax"][len(rows):]).all(), cell
        np.testing.assert_array_equal(
            np.asarray(D["scf_fermi_level_ev"][:len(rows)], dtype=float),
            np.asarray([r.get("ef", np.nan) for r in rows], dtype=float))
        assert D["state"] == p["state"], cell
        assert D["scf_converged"] == int(p["scf_converged"])
        charges = p["negf"]["charges"]
        parts = list(D["charge_part"])
        assert {k: D["charge_e"][parts.index(k)]
                for k in charges} == charges, cell
        # EVERY NEGF ROW'S CHARGES, and the run's phases.
        for c, r in enumerate(rows):
            for k, q in (r.get("charges") or {}).items():
                assert D["scf_charge_e"][c][parts.index(k)] == q
        assert D["scf_phases"] == p["scf_phases"]
    # THE BRIDGE'S CHARGE FROM 0 V -- each frame against its own 0 V point,
    # the D column (engines/transport-results.md § 8, *The device's charges*).
    for f in range(_N_FRAMES):
        zero = device_of(f, _BIAS[0])
        d = list(zero["charge_part"]).index("D")
        for v in _BIAS:
            D = device_of(f, v)
            assert D["d_change_from_0v_e"] == pytest.approx(
                D["charge_e"][d] - zero["charge_e"][d], abs=1e-9), (f, v)
    assert sorted(k for k in G if k.startswith("stages/")) == [
        "stages/electrode_L", "stages/electrode_R", "stages/seed"]
    for name in ("seed", "electrode_L", "electrode_R"):
        R = V(f"stages/{name}")
        rows = by[name]["scf"]
        assert R["scf_cycles"] == len(rows), name
        assert list(R["scf_energy_ev"][:len(rows)]) == [
            c["energy"] for c in rows], name
        assert R["fermi_level_ev"] == by[name]["fermi_ev"], name
        assert R["total_energy_ev"] == by[name]["energy_ev"], name
        assert R["state"] == by[name]["state"], name
    for p in rec["points"]:
        P = V(f"points/f{p['frame']:03d}/{bias_token(p['bias_v'])}")
        assert P["state"] == p["state"] == "finished", p["point"]


def _export(junction, monkeypatch, run, fmt, to, *asks):
    """`molbuilder jobset export` of ``run`` into ``to`` -- ``asks`` its
    further options -- the one door pointed at the junction's tree."""
    from conftest import point_the_one_door_at
    from support.road import jobset
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    r = jobset("export", "--bundle", run.bundle, "--format", fmt,
               "--to", to, *asks)
    assert r.exit_code == 0, r.output
    return r.output


def test_an_export_is_the_data_file_and_its_tables(junction, monkeypatch,
                                                   tmp_path):
    """`engines/transport-results.md` § 7, *Export*: the command's NetCDF is the data file `summarize
    task` wrote, variable for variable; its CSV is the same values as long
    tables -- T(E) at each frame, voltage and energy -- with their README;
    the report's route hands the tables over as one zip, named; and nothing
    is written into the calculation's folder.  The silent failure: an export
    whose numbers are not the data file's, or which leaves files in the
    calculation."""
    import csv
    import io
    import zipfile
    from molbuilder.task import of as task_of
    from molbuilder.transport.datafile import data_file_path, read_data_file
    from support.road import served
    from conftest import point_the_one_door_at
    from support.road import jobset
    run = junction.from_pair
    label = task_of(run.bundle).label
    before = all_written(run.bundle)
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    inside = jobset("export", "--bundle", run.bundle, "--format", "csv",
                    "--to", run.bundle / "out")
    assert inside.exit_code != 0 and "inside the calculation" in (
        inside.output), inside.output
    _export(junction, monkeypatch, run, "netcdf", tmp_path)
    _export(junction, monkeypatch, run, "csv", tmp_path)
    assert all_written(run.bundle) == before, "nothing written in it"
    want = read_data_file(data_file_path(run.bundle, label))["groups"]
    got = read_data_file(tmp_path / f"{label}.transport.nc")["groups"]
    assert sorted(got) == sorted(want)
    for path, group in want.items():
        assert got[path]["attrs"] == group["attrs"], path
        assert sorted(got[path]["variables"]) == sorted(group["variables"])
        for name, v in group["variables"].items():
            a = np.asarray(v["data"])
            b = np.asarray(got[path]["variables"][name]["data"])
            same = (np.allclose(a, b, equal_nan=True, rtol=0, atol=0)
                    if a.dtype.kind == "f" else np.array_equal(a, b))
            assert same, (path, name)
    rows = list(csv.DictReader(io.StringIO(
        (tmp_path / f"{label}.transport-csv" / "summary"
         / "frame_bias_v_energy_ev.csv").read_text())))
    summary = want["summary"]["variables"]
    T = np.asarray(summary["transmission"]["data"])
    E = np.asarray(summary["energy_ev"]["data"])
    for r in rows:
        f = int(r["frame"])
        b = list(_BIAS).index(float(r["bias_v"]))
        e = int(np.argmin(np.abs(E - float(r["energy_ev"]))))
        assert float(r["transmission"]) == T[f, b, e], r
    assert len(rows) == T.size
    readme = (tmp_path / f"{label}.transport-csv" / "README.txt").read_text()
    assert "summary/frame_bias_v_energy_ev.csv" in readme and (
        "transmission:" in readme)
    answer = served().get(
        f"/api/export?path={run.bundle / 'task.json'}&format=csv")
    assert answer.status_code == 200, answer.get_json()
    # THE ONE ROUTE TAKES WHAT THE KIND ASKS (`model/datafiles.md` § 5a): a
    # vibration's laser asked of this transport export is refused, naming
    # the kind that asks it.
    refused = served().get(
        f"/api/export?path={run.bundle / 'task.json'}&format=csv"
        f"&laser_nm=532")
    assert refused.status_code == 400 and "vibration" in \
        refused.get_json()["error"], refused.get_json()
    assert (f"{label}.transport-csv.zip"
            in answer.headers["Content-Disposition"])
    names = zipfile.ZipFile(io.BytesIO(answer.data)).namelist()
    assert f"{label}.transport-csv/README.txt" in names
    assert (f"{label}.transport-csv/summary/frame_bias_v_energy_ev.csv"
            in names)
    # THE NETCDF WITH EACH POINT'S DIGESTS, at the paths its points name.
    answer = served().get(
        f"/api/export?path={run.bundle / 'task.json'}"
        f"&format=netcdf&dos_per_orbital=1")
    assert answer.status_code == 200, answer.get_json()
    names = zipfile.ZipFile(io.BytesIO(answer.data)).namelist()
    assert f"{label}.transport-netcdf/{label}.transport.nc" in names
    named = {v["variables"]["dos_per_orbital_files"]["data"][0]["digest"]
             for k, v in want.items()
             if k.startswith("points/") and "done" in v["variables"]}
    assert named and {f"{label}.transport-netcdf/{d}" for d in named} <= set(
        names), names
    # THE OFFER THE PAGE'S ONE EXPORT BAR IS DRAWN FROM (`model/datafiles.md`
    # § 5a): the forms with their words, this kind's flag with its one form
    # and its button, its document; a folder in no calculation, none -- an
    # answer, not a refusal.
    client = served()
    offer = client.get(f"/api/export/offer?path={run.bundle / 'task.json'}"
                       ).get_json()["offer"]
    assert [(f["name"], f["words"]) for f in offer["forms"]] == [
        ("netcdf", "NetCDF"), ("csv", "CSV")], offer
    assert [(a["name"], a["form"], a["button"]) for a in offer["asks"]] == [
        ("dos_per_orbital", "netcdf", "NetCDF with DOS per orbital")], offer
    assert offer["doc"] == "engines/transport-postprocessing.md", offer
    none = client.get(f"/api/export/offer?path={run.bundle.parent}")
    assert none.status_code == 200 and none.get_json()["offer"] is None, (
        none.get_json())
    # A FORM THAT IS NOT ONE is refused as a form, before what goes with it.
    bad = client.get(f"/api/export?path={run.bundle / 'task.json'}"
                     f"&format=&dos_per_orbital=1")
    assert bad.status_code == 400 and "an export is netcdf or csv" in (
        bad.get_json()["error"]), bad.get_json()


def test_an_export_reads_no_data_file_and_says_what_is_missing(
        junction, monkeypatch, tmp_path):
    """`engines/transport-results.md` § 7, *Export* (the user, 2026-10-23: "the export should only
    contain information that is already processed"): the points whose DOS
    per orbital is not kept -- a calculation whose transmission ran and
    that `summarize task` has not read (``junction.unread``; a copy of its
    own, so a reading an export kept would land there alone) -- export
    without their DOS by region -- each reading said `not read yet` in the
    file, the export's own line saying how many and how to read them -- and
    no data file is read: no digest is there after.  The silent failure: an
    export reading a cluster's gigabytes on a press of a button, or one
    whose empty regions say nothing of why."""
    from molbuilder.parse.engines.tbtrans_nc import data_files, digest_of
    from molbuilder.task import of as task_of
    from molbuilder.transport.datafile import read_data_file
    run = copy_of(junction.unread, "exported", lambda c: None)
    label = task_of(run.bundle).label
    data = [data_files(_point(run, "transmission", v), label)["unpolarized"]
            for v in _BIAS]
    out = _export(junction, monkeypatch, run, "netcdf", tmp_path)
    assert (f"{len(_BIAS)} finished points export without their DOS by "
            f"region") in out, out
    assert not any(digest_of(d).exists() for d in data), (
        "the export read a data file")
    from molbuilder.task import bias_token
    G = read_data_file(tmp_path / f"{label}.transport.nc")["groups"]
    for v in _BIAS:
        # ONE STRUCTURE'S POINT, named by its voltage alone.
        P = G[f"points/{bias_token(v)}"]["variables"]
        assert "not read yet" in str(P["dos_per_orbital_reading"]["data"])
        assert np.isnan(np.asarray(P["dos_region_per_ev"]["data"], float)).all()
        # NOT KEPT, SO NOT KNOWN: which atoms its DOS covers is the fill.
        assert (np.asarray(P["dos_atom"]["data"]) == -1).all()


def test_a_scripts_read_of_a_sorted_run_stands_on_the_persons_atoms(junction):
    """`model/atom-index.md` § 5.4, *A reading of a run's own file says whose
    order it hands back*: the seed run sorted its atoms, so `read_steps` crosses
    its rows and `parse` says whose its own are.  Each is checked against what
    SIESTA itself wrote, its `.FA`, at the atom's engine index from the
    junction's order record.  The silent failure: a force or a position read as
    the person's atom i, which is the engine's -- measured 22 Angstrom off on
    this junction."""
    from molbuilder.postprocess import atom_index_map, parse, read_steps, read_xv
    from molbuilder.runs import run_of
    run = junction
    seed = run.attempt("seed")
    steps = read_steps(seed)
    assert steps.atom_index_map.listed_by == "user_index"
    # THE JUNCTION'S ELECTRODES ARE LABELLED HELD, AND THE SEED MOVES NOTHING:
    # the run's own output says it holds none.
    assert steps.held_atoms == ()
    atoms = atom_index_map(seed)
    assert atoms.user != atoms.engine, "this junction's sort moved nothing"
    engine_of = atoms.map_to_engine_index(list(range(atoms.n_atoms)))
    out = run_of(seed).stdout
    # ITS LADDER ROW COUNTS ITS SCF AS ITS OUTPUT DOES (`web/results.md`
    # § 2.4), one step a cycle.
    from molbuilder import calculation
    from molbuilder.jobset.runstatus import ladder_view
    from molbuilder.parse.engines.siesta_reader import read_output
    cycles = len(read_output(out).finish()["steps"][-1]["scf_history"])
    row, = [r for r in ladder_view(calculation.open(run.bundle))["stages"]
            if r["name"] == "seed"]
    assert cycles and row["result_line"] == f"{cycles} SCF steps", row
    forces = [row.split() for row in
              next(seed.glob("*.FA")).read_text().splitlines()[1:]]
    forces = np.array([[float(v) for v in row[1:4]] for row in forces])
    np.testing.assert_allclose(steps.forces_ev_per_ang[-1], forces[engine_of],
                               atol=1e-6)
    said = parse(out)
    assert said.atom_index_map.listed_by == "engine_index"
    np.testing.assert_allclose(said.frames[-1].forces, forces, atol=1e-6)
    xv = read_xv(next(seed.glob("*.XV")))
    mine, _ = atoms.map_rows_to_user_order(xv.positions)
    np.testing.assert_allclose(mine, steps.last.positions, atol=1e-5)
    # THE SAME FILE READ WITH THE RUN'S ORDER ON IT, not a row of it taken as
    # the person's atom by the structure's own answers.
    read = parse(next(seed.glob("*.XV")))
    assert (read.structure.map_to_user_index(engine_of)
            == list(range(atoms.n_atoms)))
    np.testing.assert_allclose(read.structure.restored().positions,
                               steps.last.positions, atol=1e-5)


def test_the_files_say_which_index_their_atoms_are_listed_by(junction):
    """`model/atom-index.md` § 5: the data file is listed by user index,
    each atom's engine index the composed junction's order record's; a
    point's digest by engine index, each atom's user index the same
    record's; `molbuilder atom-index` says so of the point's folder and maps
    an index each way.  The silent failure: a script asking sisl about the
    wrong atoms, nothing in its file it could have checked."""
    from molbuilder.atom_index import atom_index_map
    from molbuilder.parse.engines.tbtrans_nc import data_files, digest_of
    from molbuilder.task import of as task_of
    from molbuilder.transport.compose import recorded_junction
    from molbuilder.transport.datafile import data_file_path
    from support.road import molbuilder
    run = junction
    label = task_of(run.bundle).label
    composed = recorded_junction(run.bundle).structure
    n = composed.n_atoms
    # THE CHAIN'S ORDER, as the junction is built (`_CHAIN`) -- the
    # expectation, never the map's code nor a record that may be missing.
    engine_of_user = list(_CHAIN["original_to_sorted"])
    user_of_engine = list(_CHAIN["sorted_to_original"])
    assert composed.atom_order is not None
    assert list(composed.atom_order.original_to_sorted) == engine_of_user
    data = atom_index_map(data_file_path(run.bundle, label))
    assert (data.listed_by, list(data.user), list(data.engine)) == (
        "user_index", list(range(n)), engine_of_user)
    point = _point(run, "transmission", _BIAS[0])
    digest = digest_of(data_files(point, label)["unpolarized"])
    kept = atom_index_map(digest)
    assert (kept.listed_by, list(kept.user), list(kept.engine)) == (
        "engine_index", user_of_engine, list(range(n)))
    assert kept.stated_by == str(digest)
    out = molbuilder("atom-index", str(point), "--to-engine", "0").output
    assert f"user index 0 -> engine index {engine_of_user[0]}" in out, out
    out = molbuilder("atom-index", str(point), "--to-user",
                     str(engine_of_user[0])).output
    assert "-> user index 0" in out, out
    # A LEAD'S FILE GATHERED INTO THE DEVICE RUN is its electrode cell's own
    # (`model/atom-index.md` § 4.2, I6) -- refused, never answered with the junction's map.
    from molbuilder.kind_table import rung_label
    from molbuilder.atom_index import AtomIndexUnknown
    lead = (_point(run, "device", _BIAS[0])
            / f"{rung_label(label, 'electrode_L')}.TSHS")
    with pytest.raises(AtomIndexUnknown, match="electrode_L stage's file"):
        atom_index_map(lead)
    # ...AND IN ITS OWN RUN it is that run's, a structure of its own: the
    # engine column alone.
    own = atom_index_map(run.attempt("electrode_L")
                         / f"{rung_label(label, 'electrode_L')}.XV")
    assert (own.listed_by, own.user) == ("engine_index", None), own
    # A FILE OF A RUN OF POINTS' OWN FOLDER, not a point's -- its launch
    # record -- is no run's file: refused, naming its points.
    from molbuilder.runfiles import LAUNCH_RECORD_FILE
    with pytest.raises(AtomIndexUnknown,
                       match="its run's own file, not a point's"):
        atom_index_map(run.attempt("device") / LAUNCH_RECORD_FILE)


def test_a_scripts_parse_keeps_a_reading_that_states_both_indices(
        junction):
    """`model/parse.md` § 3, § 5e: `molbuilder.postprocess.parse` of a
    transmission point's `.TBT.nc` no reading is kept of -- a copy of the
    calculation `summarize task` has not read (``junction.unread``; a copy
    of its own, since the parse keeps a reading in it) -- hands the parser
    the point's run's map, so the reading it keeps states each atom's user
    and engine index -- as the report's own reading does.  The silent
    failure: a person's script keeping a reading the report then calls out
    of date, reading the cluster's gigabytes again."""
    from molbuilder.atom_index import atom_index_map
    from molbuilder.parse.engines.tbtrans_nc import (data_files, digest_of,
                                                     kept_state)
    from molbuilder.postprocess import parse
    from molbuilder.task import of as task_of
    run = copy_of(junction.unread, "parsed", lambda c: None)
    label = task_of(run.bundle).label
    data = data_files(_point(run, "transmission", _BIAS[0]),
                      label)["unpolarized"]
    # THE ROW'S PREMISE: no reading kept, so the one written is the parse's.
    assert kept_state(data).state == "missing", kept_state(data)
    got = parse(data)
    want = atom_index_map(data.parent)
    assert (got.atom_index_map.user, got.atom_index_map.engine) == (
        want.user, want.engine), got.atom_index_map
    written = atom_index_map(digest_of(data))
    assert (written.user, written.engine) == (want.user, want.engine)


def test_a_scripts_read_structure_gives_the_map_of_what_it_returns(junction):
    """`model/parse.md` § 3; `model/atom-index.md` § 5.4:
    `postprocess.read_structure` of the calculation's junction -- the
    engine's record, its atoms in TranSIESTA's order -- returns it in the
    user order with the atom index map OF THAT STRUCTURE: listed by user
    index, row u's engine index the row of the engine's record that atom is.
    The silent failure: a script asks sisl about row u of the returned
    structure through the file's own map, listed by engine index -- another
    atom."""
    from molbuilder.postprocess import read_structure
    from molbuilder.workingcopy_structure import StructureCodec
    path = junction.bundle / _record(junction)["junction_file"]
    struct, atoms, _said = read_structure(path)
    record = StructureCodec().load(path)
    assert atoms.listed_by == "user_index"
    assert list(atoms.engine) != list(range(struct.n_atoms)), (
        "the junction's sort moved no atom: this row bounds nothing")
    for u in range(struct.n_atoms):
        assert np.allclose(struct.positions[u],
                           record.positions[atoms.engine[u]]), u


def test_the_data_file_holds_the_calculations_own_records(junction):
    """`engines/transport-results.md` § 6, *the data file*: the calculation's own records -- its
    description, template and job request, each the file's text -- the
    provenance chain, and each point's transmission k-points, as the
    record states them.  The silent failure: a result no one can rerun or
    compare, its settings left behind."""
    from molbuilder.job_request import path_of as request_path
    from molbuilder.task import of as task_of, path_of as task_path
    from molbuilder.template_file import template_path
    from molbuilder.transport.datafile import data_file_path, read_data_file
    run = junction
    label = task_of(run.bundle).label
    got = read_data_file(data_file_path(run.bundle, label))
    attrs = got["attrs"]
    assert attrs["description"] == task_path(run.bundle).read_text()
    assert attrs["template"] == template_path(run.bundle, label).read_text()
    assert attrs["job_request"] == request_path(run.bundle).read_text()
    rec = _record(run)
    assert attrs["provenance_chain"] == rec["provenance"]["chain"]
    from molbuilder.task import bias_token
    for p in rec["points"]:
        P = got["groups"][f"points/{bias_token(p['bias_v'])}"]["variables"]
        assert P["tbt_kpoints"]["data"] == p["k_points"], p
        assert P["tbt_kpoint_method"]["data"] == p["k_method"], p


def test_a_ladder_without_a_transmission_exports_what_exists(
        junction, monkeypatch, tmp_path):
    """`engines/transport-results.md` § 7, *Export* (the user, 2026-10-22: "export what exists"): a
    calculation whose transmission never ran exports its rungs' facts and
    every SCF history -- the seed's, the leads', the device's -- its energy
    axis empty, where `summarize task` refuses.  The silent failure: the
    convergence of a ladder still running out of reach until it ends --
    and why each value is what it is: each run's state in the run door's
    sentence, and at every voltage why there is no frames' average, as the
    record says them."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.task import of as task_of
    from molbuilder.transport.datafile import read_data_file
    from molbuilder.transport.record import collect_record
    run = junction.single
    _export(junction, monkeypatch, run, "netcdf", tmp_path)
    G = read_data_file(
        tmp_path / f"{task_of(run.bundle).label}.transport.nc")["groups"]

    def V(group):
        return {k: v["data"] for k, v in G[group]["variables"].items()}
    S = V("summary")
    assert len(S["energy_ev"]) == 0
    assert not np.asarray(S["done"]).any()
    names = ["seed", "electrode_L", "electrode_R"]
    assert sorted(k for k in G if k.startswith("stages/")) == sorted(
        f"stages/{n}" for n in names)
    assert all(V(f"stages/{n}")["scf_cycles"] > 0 for n in names)
    devices = [k for k in G if k.endswith("/device")]
    assert len(devices) == len(S["bias_v"]) and all(
        V(k)["scf_cycles"] > 0 for k in devices), devices
    rec = collect_record(open_calculation(run.bundle), partial=True)
    stage = {s["stage"]: s for s in rec["stages"]}
    assert [V(f"stages/{n}")["detail"] for n in names] == [
        stage[n]["detail"] for n in names]
    assert all(V(f"stages/{n}")["detail"] for n in names)
    device = stage["device"].get("by_point") or [stage["device"]]
    assert {str(V(k)["detail"]) for k in devices} == {
        d["detail"] for d in device}
    assert list(S["average_why"]) == [rec["average"]["why"]] * len(
        S["bias_v"]), S["average_why"]


def test_the_command_line_says_what_the_temperature_means(junction):
    """`engines/vibration-frames.md` § 6: `molbuilder frameset from-mode`
    prints the mode's state -- here thermal at the temperature stated --
    its mean number of quanta and its spread against its zero-point
    amplitude -- the numbers the pair it wrote states -- then each frame and
    where the pair is.  The silent failure: a set written at a state the
    person never sees the meaning of, or a printout of other numbers than
    the file's."""
    from molbuilder.workingcopy_structure import StructureCodec
    pair = StructureCodec().load(junction.tree / junction.frame_set,
                                 frames=True)
    rows = {r["name"]: r["value"] for r in pair.customized_rows(None)}
    said = junction.frameset_cli
    # THE STATE IN THE SET'S WORDS (§ 2: the chain's steps, its thermal
    # start's mean quanta on the mode).
    assert f"thermal at {_TEMPERATURE_K:g} K (" in said, said
    assert (f"it holds "
            f"{rows['mean_quanta']:.4g} quanta on average; its spread is "
            f"{rows['spread_amu12_ang'] / rows['zero_point_amplitude_amu12_ang']:.4g}"
            f" times its zero-point amplitude") in said, said
    assert f"wrote {junction.tree / junction.frame_set}" in said, said


def test_the_spectrum_viewers_door_writes_the_same_doors_set(junction):
    """`web/spectra.md` § 4.3: the viewer's door asks the doors' one set --
    seven frames of the same mode at the same temperature, each frame's
    position along the mode and weight as the seven-point rule gives them,
    and its outermost frames moving the atom that moves most as far as the
    dialog said they would, the load door's answer at that temperature; the
    same path asked again is refused, never written over.  The silent
    failures: a door that drops the rule it was asked (three frames written
    when seven were), a dialog promising another move than the frames make,
    a pair written over that a calculation cites."""
    (status, said), (again, refused) = junction.frameset_said
    assert status == 200 and said["ok"], said
    assert said["path"] == "P/structure/frames7.xyz", said
    frames = said["frames"]
    assert [f["q_sigma"] for f in frames] == pytest.approx(
        [2 ** 0.5 * x for x in _X7], rel=1e-9, abs=1e-12)
    assert [f["weight"] for f in frames] == pytest.approx(
        [w / np.pi ** 0.5 for w in _W7], rel=1e-9)
    shown = junction.frameset_shown
    assert shown["ok"], shown
    assert shown["results"]["frameset_state"] == {
        "temperature_k": _TEMPERATURE_K}
    (m,) = [m for m in shown["results"]["modes"]
            if m["index_1based"] == junction.frameset_mode]
    assert max(f["max_atom_displacement_ang"] for f in frames) == \
        pytest.approx(m["frameset"]["outermost_move_ang"]["7"], rel=1e-9)
    assert again == 400 and "already exist" in refused["error"], refused


def test_the_tab_cites_a_frame_set_and_answers_its_rows_as_stored(junction):
    """`engines/transport-tab.md` § 2: the Transport tab cites either kind of `engines/transport.md` § 3.1 -- and for a
    pair the describe door answers its frames as the set stores them: a
    mode's set its rows by name, value and unit and its weights
    (transport's `frame_average.answer`), none interpreted -- no words, no
    meaning, nothing of what made the frames (the user, 2026-11-26); a run
    one structure; and the same frames stating no weight refused by name,
    the describe door's answer the refusal with the way on, the shared
    panel answering none (`model/structure.md` § 2.2f; the user,
    2026-11-26: "weight ... is required").  The shared panel
    asks the pseudopotential directory of the person exactly for a pair,
    which brings none; Task setup's folder answer and the Results tab's
    record answer echo the frame-set calculation's frames as the describe
    door states them.  THE SILENT FAILURES: a card stating rows, weights or
    moves the cited set does not hold, so a person cites frames they
    misread; a transport answer interpreting the maker's rows; a pair not
    asked its pseudopotential directory, described with none."""
    from molbuilder.persist import sha256_of
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.vibration_frames import MASS_CHANNEL, ROWS
    from molbuilder.workingcopy_structure import StructureCodec
    # WHAT THE CARD SHOWS, the rows the script wrote -- the pair's own,
    # read back -- never from the definition's reader.
    pair = StructureCodec().load(junction.tree / junction.frame_set,
                                 frames=True)

    def stated(name, frame=None, key="value"):
        return next(r[key] for r in pair.customized_rows(frame)
                    if r["name"] == name)
    expect = {
        "structure": [{"name": n, "value": stated(n), "unit": u}
                      for n, u in _SET_ROWS],
        "columns": [{"name": n, "unit": u} for n, u in _FRAME_ROWS],
        "frames": [[stated(row[0], f) for row in _FRAME_ROWS]
                   for f in range(_N_FRAMES)],
        "weights": [stated("weight", f) for f in range(_N_FRAMES)],
        "weight_sum": pytest.approx(1.0, abs=1e-12),
        "warnings": [],
    }
    # ...and those rows the doors': its weights, its nodes, the
    # temperature stated, the mode's quanta and spread at it, and the
    # outermost move measured on the frames written.
    assert [row[-1] for row in expect["frames"]] == pytest.approx(
        list(_WEIGHTS), rel=1e-12)
    assert [row[3] for row in expect["frames"]] == pytest.approx(
        list(_NODES_SIGMA), rel=1e-12)
    assert stated("temperature_k") == _TEMPERATURE_K
    n = 1.0 / np.expm1(stated("frequency_cm1") * _C2_CM_K / _TEMPERATURE_K)
    assert stated("mean_quanta") == pytest.approx(n, rel=1e-6)
    assert stated("spread_amu12_ang") == pytest.approx(
        stated("zero_point_amplitude_amu12_ang") * (2 * n + 1) ** 0.5,
        rel=1e-9)
    assert {n: stated(n) for n in _SAMPLING} == _SAMPLING
    # ...the run the doors read and its result's sha256, as the set's own
    # rows state them (`engines/vibration-frames.md` § 5.1).
    assert stated("vibration_run") == junction.vibration
    assert stated("vibration_result_sha256") == sha256_of(on_label_at(
        junction.tree / junction.vibration, ROLE_SPECTRA))
    # ...the masses the coordinates are measured with, the pair's channel;
    # ...every row written with its meaning, the vocabulary's own words
    # (`engines/vibration-frames.md` § 5.1).
    assert all(float(v) > 0 for v in
               pair.annotations[MASS_CHANNEL].data.values())
    means = {r.name: r.means for r in ROWS}
    for frame in (None, *range(_N_FRAMES)):
        for r in pair.customized_rows(frame):
            assert r["note"] == means[r["name"]], (frame, r)
    # ...and every number a frame states is ITS COORDINATES' -- each atom's
    # move from frame 0, as the .xyz holds them to its six decimals, and the
    # position along the mode from them and the masses -- so a frame written
    # at another step than its rows say is told apart.
    xyz = np.asarray(pair.frames, dtype=float)
    masses = np.asarray([float(pair.annotations[MASS_CHANNEL].data[i])
                         for i in range(pair.n_atoms)])
    for f in range(_N_FRAMES):
        moved = xyz[f] - xyz[0]
        each = np.linalg.norm(moved, axis=1)
        assert stated("max_atom_displacement_ang", f) == pytest.approx(
            each.max(), abs=2e-6), f
        assert stated("displacement_ang", f) == pytest.approx(
            np.linalg.norm(moved), abs=1e-5), f
        assert abs(stated("q_amu12_ang", f)) == pytest.approx(
            np.sqrt((masses * each ** 2).sum()), abs=1e-4), f
    assert stated("max_displacement_ang") == pytest.approx(
        np.linalg.norm(xyz - xyz[0], axis=2).max(), abs=2e-6)
    fields = {}
    described, schema = junction.tab_said["frames stating no weight"]
    assert described["ok"] and described["citation"] is None, described
    assert "unweighted.xyz is a frame set whose weights break the rule: no " \
        "frame states a weight: every frame's weight is required, their " \
        "sum 1 -- assign them: postprocess.with_weights" in \
        described["summary"], described["summary"]
    assert not schema["ok"] and "no frame states a weight" in \
        schema["error"], schema
    for kind, (described, schema) in junction.tab_said.items():
        if kind == "frames stating no weight":
            continue
        assert described["ok"] and described["citation"], (kind, described)
        assert schema["ok"], (kind, schema)
        fields[kind] = {f["name"] for sec in schema["schema"]["sections"]
                        for f in sec["fields"]}
    assert junction.tab_said["mode's set"][0]["frame_set"] == {
        "n_frames": _N_FRAMES, "definition": expect, "said": []}
    assert junction.tab_said["run"][0]["frame_set"] == {
        "n_frames": 1, "definition": None, "said": []}
    assert "psml_lib" in fields["mode's set"]
    assert "psml_lib" not in fields["run"]
    # TASK SETUP, THE RESULTS TAB AND THE TAB'S REUSE ANSWER ECHO THE SAME
    # FRAMES, through the same helper (`web/task-setup.md` § 3,
    # `web/results.md` § 2.5, `engines/transport-reuse.md` § 3) -- the last
    # two of the frames the calculation ran, the pair's files checked
    # against the record and found as pinned.
    for answer in (junction.folder_said, junction.average_waiting,
                   junction.reuse_said):
        assert answer["frame_set"] \
            == junction.tab_said["mode's set"][0]["frame_set"]


def test_a_cited_pair_edited_after_the_calculation_is_said_until_put_back(
        junction, monkeypatch):
    """`engines/transport-tab.md` § 2, `engines/transport.md` § 3.1, `web/task-setup.md` § 3: the
    person edits the frame set a calculation cited, after it ran; the
    Results tab's record answer, the Transport tab's reuse answer and Task
    setup's folder answer say, beside the frames the calculation ran, that the pair is not as its record pinned -- naming the file
    edited, not the other, and the way on; put back as it was, nothing is
    said.  Transport's own word of its citation, the one thing its card
    adds to the set's rows.  Then the person changes a frame's weight
    through the structure's own writer: Task setup still draws the frames
    the calculation composed and ran, as the Results tab does, its weights
    the ones it ran.  THE SILENT FAILURES: a report showing frames as the
    ones the calculation ran while the pair beside them says otherwise,
    unsaid; Task setup drawing the edited pair under words that call it the
    calculation's."""
    from conftest import point_the_one_door_at
    from support.road import served
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    pair = junction.tree / junction.frame_set
    client = served()

    def said():
        record = client.get("/api/transport/record?path="
                            f"{junction.from_pair.bundle}").get_json()
        reuse = client.get("/api/transport/describe_attempt?path="
                           "P/transport/F&engine=siesta").get_json()
        folder = client.get("/api/task-setup/folder?dir="
                            f"{junction.from_pair.bundle}").get_json()
        return (record["frame_set"]["said"], reuse["frame_set"]["said"],
                folder["frame_set"]["said"])
    as_it_was = pair.read_bytes()
    try:
        # THE PERSON EDITS IT, as an editor saves it: its bytes another.
        pair.write_bytes(as_it_was + b"\n")
        for got in said():
            assert len(got) == 1, got
            assert pair.name in got[0] and "molstruct" not in got[0], got
            assert got[0].endswith("cite the pair as it is now in a new "
                                   "calculation, or put it back"), got
    finally:
        pair.write_bytes(as_it_was)
    assert said() == ([], [], []), said()
    # A FRAME'S WEIGHT CHANGED by the structure's own writer, both files
    # rewritten: Task setup draws the weights the calculation ran.
    from molbuilder.workingcopy_structure import StructureCodec
    from molbuilder.sidecars.molstruct import sidecar_path_for
    sidecar = sidecar_path_for(pair)
    both = (pair.read_bytes(), sidecar.read_bytes())
    ran = client.get("/api/transport/record?path="
                     f"{junction.from_pair.bundle}").get_json()["frame_set"]
    try:
        edited = StructureCodec().load(pair, frames=True)
        edited.set_customized("weight", 0.5, unit="1", frame=0)
        StructureCodec().write(edited, pair)
        folder = client.get("/api/task-setup/folder?dir="
                            f"{junction.from_pair.bundle}").get_json()
        assert folder["frame_set"]["definition"] == ran["definition"]
        assert folder["frame_set"]["said"], folder["frame_set"]
    finally:
        pair.write_bytes(both[0])
        sidecar.write_bytes(both[1])


#: Two roundings stand between a point's total DOS as TBtrans printed it
#: (`.TBT.AVDOS`, eight digits: at most 5e-8 relative) and its digest's
#: orbitals summed (TBtrans's single precision, which the digest keeps:
#: 6e-8) -- `model/parse.md` § 5e.
_PRINTED_AND_SINGLE_RTOL = 2e-7


@pytest.mark.parametrize("ask", _PDOS_ASKS, ids=lambda a: a["name"])
def test_a_selections_pdos_is_asked_at_its_frame_and_voltage(junction, ask):
    """`web/results.md` § 2.5: the PDOS of a selection is asked at the
    selected frame and voltage -- the per-orbital DOS summed over the atoms'
    orbitals, so every atom of the junction (the device region's counted,
    the rest named outside it) is that point's total DOS, and the bridge's
    atoms its bridge's, as the record states them, and no other point's; the
    atoms named in the user order, asked and answered (`model/atom-index.md`
    § 4.2, I1); a frame set's point names its frame, one structure's names
    none, and either asked otherwise is refused by name (`web/web-api.md`,
    `/api/transport/pdos`).  THE SILENT FAILURE: a selection's PDOS summed at
    another frame or voltage than asked, or over the atoms in TranSIESTA's
    order while named in yours -- a curve of other atoms drawn as the
    selection's."""
    status, body = junction.pdos_said[ask["name"]]
    if "refused" in ask:
        assert status == 400 and ask["refused"] in body["error"], body
        return
    assert status == 200 and body["ok"], body
    asked = sorted(ask.get("atoms", range(len(_LISTED))))
    assert sorted(body["atoms"] + body["outside_device"]) == asked, body

    def curve(p):
        dos = p["dos"]
        return dos["by_label"][ask["region"]] if "region" in ask \
            else dos["total"]
    points = _record(junction.from_pair)["points"]
    point = next(p for p in points if (p["frame"], p["bias_v"]) == ask["at"])
    assert body["energy_ev"] == point["dos"]["energy_ev"]
    # A REGION is the same digest's orbitals summed; the TOTAL is TBtrans's
    # printed one (`model/parse.md` § 5e).
    rtol = 1e-9 if "region" in ask else _PRINTED_AND_SINGLE_RTOL
    assert np.allclose(body["pdos"], curve(point), rtol=rtol,
                       atol=0), ask["name"]
    others = [p for p in points if (p["frame"], p["bias_v"]) != ask["at"]]
    assert others and not any(
        np.allclose(body["pdos"], curve(p), rtol=1e-6, atol=0)
        for p in others), "the points' DOS do not tell them apart"


#: A PDOS OF CHOSEN ATOMS FROM THE FILES (`engines/transport-results.md` § 6),
#: a mixed selection each -- atoms, labels and regions together, an atom
#: named twice -- at a frame set's point and at one structure's.
_FILE_PDOS = (
    {"name": "atoms, a label and a region at a frame set's point",
     "calc": "from_pair", "frame": 1, "bias": 0.2,
     "atoms": (_at(0), _at(_LEAD)), "labels": ("R-electrode",),
     "regions": ("bridge",), "orbitals": "all"},
    {"name": "a region's s orbitals", "calc": "from_pair", "frame": 2,
     "bias": 0.0, "regions": ("bridge",), "orbitals": "s"},
    {"name": "one structure's point", "calc": None, "frame": None,
     "bias": 0.2, "labels": ("bridge",), "atoms": (_at(1),),
     "orbitals": "all"},
)


@pytest.mark.parametrize("ask", _FILE_PDOS, ids=lambda a: a["name"])
def test_a_pdos_from_the_files_is_the_reports(junction, ask, tmp_path,
                                             monkeypatch):
    """`engines/transport-results.md` § 6, *A PDOS of the atoms you choose,
    from the files* (the user, 2026-11-16: "go with option 3, and allow
    mixed selections"): `postprocess.pdos` of a selection -- the union of
    the atoms, labels and regions named -- read from the data file and the
    point's digests, is the report's PDOS of the same atoms
    (`record.selection_pdos`, the route's), energy for energy; and the same
    from the NetCDF export with each point's DOS per orbital, unpacked
    where no `.TBT.nc` is.

    THE SILENT FAILURES: a notebook's curve of other atoms, another point or
    another orbital type than the report draws; an export whose digests do
    not answer away from the calculation."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.postprocess import pdos
    from molbuilder.task import bias_token, of as task_of
    from molbuilder.transport.compose import recorded_junction
    from molbuilder.transport.datafile import data_file_path
    from molbuilder.transport.record import selection_pdos
    run = getattr(junction, ask["calc"]) if ask["calc"] else junction
    label = task_of(run.bundle).label
    point = ("" if ask["frame"] is None else f"f{ask['frame']:03d}/") + \
        bias_token(ask["bias"])
    # THE ATOMS THE SELECTION NAMES, by the composed junction's own labels.
    regions = recorded_junction(run.bundle).structure.restored().labels()
    union = set(ask.get("atoms", ()))
    for name in ask.get("labels", ()) + ask.get("regions", ()):
        union.update(int(a) for a in regions[name])
    calc = open_calculation(run.bundle)
    page = selection_pdos(calc, ask["bias"], sorted(union), ask["orbitals"],
                          frame=ask["frame"])
    asked = {k: ask[k] for k in ("atoms", "labels", "regions") if k in ask}

    def same(got):
        assert got["energy_ev"] == page["energy_ev"]
        assert np.allclose(got["pdos"], page["pdos"], rtol=1e-12, atol=0)
        assert (got["atoms"], got["outside_device"]) == (
            page["atoms"], page["outside_device"])
        assert got["orbitals"] == ask["orbitals"]
    same(pdos(data_file_path(run.bundle, label), point,
              orbitals=ask["orbitals"], **asked))
    # FROM THE EXPORT, away from the calculation, as the command writes it:
    # no .TBT.nc beside.
    _export(junction, monkeypatch, run, "netcdf", tmp_path,
            "--dos-per-orbital")
    assert not list(tmp_path.rglob("*.TBT.nc")), "an export holds no .TBT.nc"
    same(pdos(tmp_path / f"{label}.transport-netcdf"
              / data_file_path(run.bundle, label).name,
              point, orbitals=ask["orbitals"], **asked))


def test_a_pdos_of_a_point_that_shares_energies_is_the_reports(
        junction, reused, monkeypatch):
    """`engines/transport-reuse.md` § 8, `engines/transport-results.md` § 6, *A PDOS of the atoms you choose, from the files*:
    at a point that shares energies with a finished calculation's -- its
    own run's energies and its `shared/` digest joined -- `postprocess.pdos`
    reads both digests the file names and joins them on the point's own
    grid as the report does (`energies.joined`), so its curve is the
    report's.  The calculation is the fitted window's, summarized on a copy
    of its own.

    THE SILENT FAILURE: a PDOS over part of the point's grid, or over the
    finished calculation's energies alone."""
    from conftest import point_the_one_door_at
    from support.road import jobset
    from molbuilder.calculation import open as open_calculation
    from molbuilder.postprocess import pdos
    from molbuilder.task import of as task_of
    from molbuilder.transport.compose import recorded_junction
    from molbuilder.transport.datafile import data_file_path, read_data_file
    from molbuilder.transport.record import selection_pdos
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)

    def summarized(copy):
        r = jobset("summarize", "task", "--bundle", copy.bundle)
        assert r.exit_code == 0, r.output
    copy = copy_of(reused["fitted"], "pdos", summarized)
    label = task_of(copy.bundle).label
    path = data_file_path(copy.bundle, label)
    groups = read_data_file(path)["groups"]
    sharing = [k for k, g in groups.items() if k.startswith("points/")
               and any("shared/" in d["digest"] for d in g["variables"].get(
                   "dos_per_orbital_files", {}).get("data") or ())]
    assert sharing, "no point of the fitted window names a shared digest"
    bridge = sorted(int(a) for a in recorded_junction(
        copy.bundle).structure.restored().label("bridge"))
    for k in sharing:
        bias = float(groups[k]["variables"]["bias_v"]["data"])
        got = pdos(path, k[len("points/"):], regions=("bridge",))
        page = selection_pdos(open_calculation(copy.bundle), bias, bridge,
                              "all")
        assert got["energy_ev"] == page["energy_ev"], k
        assert np.allclose(got["pdos"], page["pdos"], rtol=1e-12, atol=0), k


def test_a_pdos_from_the_files_refuses_a_digest_read_again(junction,
                                                          monkeypatch):
    """`engines/transport-results.md` § 6: a digest is read as the reading the
    data file was composed from -- one read again from another version of
    its data file is refused by name, the way on said.  The other version is
    caused as TBtrans rewriting the file would leave it: its modification
    time moved (the digest's version is the file's size and time, `model/
    parse.md` § 5e) -- a second TBtrans run the cost of this alone -- and
    the person's *Read again*, as the DOS tab asks it (`POST
    /api/transport/digest`, `web/results.md` § 4's digest row), which
    answers each folder a kept digest lies in, whole, for the page to
    announce (`digest_folders`, `web/web-api.md`).

    THE SILENT FAILURE: a PDOS summed from a reading the data file's
    regions were not, its curve of another run drawn beside the file's; or
    the digests written while the file tree, told of no folder, still shows
    each point's folder without them."""
    from conftest import point_the_one_door_at
    from molbuilder.parse.engines.tbtrans_nc import data_files, digest_of
    from molbuilder.postprocess import pdos
    from molbuilder.task import of as task_of
    from molbuilder.transport.datafile import data_file_path
    from molbuilder.transport.tbtnc import TbtError
    from support.road import served
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)

    def read_again(copy):
        label = task_of(copy.bundle).label
        nc = data_files(_point(copy, "transmission", 0.2, frame=0),
                        label)["unpolarized"]
        st = nc.stat()
        os.utime(nc, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
        r = served().post("/api/transport/digest",
                          json={"path": str(copy.bundle), "fresh": True})
        copy.said["read again"] = Said(r.status_code, json.dumps(r.get_json()))
    copy = copy_of(junction.from_pair, "read-again", read_again)
    label = task_of(copy.bundle).label
    said = json.loads(copy.said["read again"].output)
    assert copy.said["read again"].exit_code == 200 and said["ok"], said
    # EACH FOLDER A KEPT DIGEST LIES IN, whole: a digest is written beside
    # its data file (`tbtrans_nc.digest_of`), so the folders announced are
    # the kept files' own, each holding its digest.
    kept = [copy.bundle / o["file"] for o in said["outcomes"]
            if o["state"] == "kept"]
    assert kept and all(digest_of(f).exists() for f in kept), said["outcomes"]
    assert said.get("digest_folders") == sorted({str(f.parent)
                                                 for f in kept}), said
    with pytest.raises(TbtError, match="is not the reading .* was composed "
                                       "from .* summarize or export again"):
        pdos(data_file_path(copy.bundle, label), "f000/v0.2",
             regions=("bridge",))


def test_summarize_keeps_each_points_reading_and_its_digest_reads_alone(
        junction):
    """`model/parse.md` § 5e, `engines/transport-results.md` § 4: `summarize
    task` reads each transmission point's data file, saying so, keeps its
    reading beside it and the record states it kept; the digest describes
    itself, so a person's script reads it with netCDF4 alone -- its schema
    and the data file it read; the device's DOS per orbital, whose columns
    summed are the total DOS TBtrans printed, each column's atom one of the
    device's; each atom's element and position; TBtrans's own T(E), on the
    record's energies.  The silent failure: a digest a script cannot use
    alone -- its elements gone when the Hamiltonian's geometry is not found,
    its orbitals summed not the total TBtrans printed."""
    import netCDF4
    from molbuilder.parse.engines.tbtrans_nc import (DIGEST_SCHEMA,
                                                     data_files, digest_of,
                                                     kept_state)
    from molbuilder.task import of as task_of
    _said(junction, "summarize", "its DOS per orbital, kept beside it")
    label = task_of(junction.bundle).label
    for p in _record(junction)["points"]:
        folder = _point(junction, "transmission", p["bias_v"])
        data = data_files(folder, label)["unpolarized"]
        assert kept_state(data).state == "kept"
        assert [d["state"] for d in p["digest"]] == ["kept"], p["digest"]
        with netCDF4.Dataset(str(digest_of(data))) as ds:
            assert ds.schema == DIGEST_SCHEMA
            assert ds.data_file == data.name
            assert int(ds.data_file_size) == data.stat().st_size
            assert list(ds["energy_ev"][:]) == p["dos"]["energy_ev"]
            dos = np.asarray(ds["orbital_dos_per_ev"][:], dtype=float)
            assert np.allclose(dos.sum(axis=1), p["dos"]["total"],
                               rtol=_PRINTED_AND_SINGLE_RTOL, atol=0)
            assert (set(ds["device_orbital_atom"][:])
                    <= set(ds["device_atom"][:]))
            assert list(ds["element"][:]) == ["H"] * len(_LISTED)
            assert ds["position_ang"].shape == (len(_LISTED), 3)
            assert list(ds["transmission"][:]) == p["transmission"]
            # EACH LEAD'S DOS OVER THE LEAD AXIS (`model/datafiles.md`
            # § 9.6): a lead's row as the record reads TBtrans's file; the
            # last lead's spectral row the fill, TBtrans writing none.
            # THE SILENT FAILURE: a row under another lead's name.
            leads = [str(x) for x in ds["lead"][:]]
            for name, key in (("lead_spectral_dos_per_ev", "lead_spectral"),
                              ("lead_bulk_dos_per_ev", "lead_bulk")):
                rows = np.asarray(ds[name][:], dtype=float)
                stated = p["dos"].get(key) or {}
                for k, lead in enumerate(leads):
                    if lead in stated:
                        assert np.allclose(rows[k], stated[lead]), (name, lead)
                    else:
                        assert np.isnan(rows[k]).all(), (name, lead)
            assert leads[-1] not in (p["dos"].get("lead_spectral") or {})
            # ITS K-POINTS, LEADS AND DEVICE (`model/datafiles.md` § 9.6), as
            # the contract states them: the weights sum to 1; each atom's
            # first orbital, from 0, one past the last; the left lead's
            # chemical potential at +V/2, the right's at -V/2.
            assert float(np.sum(ds["kpoint_weight"][:])) == pytest.approx(1.0)
            assert ds["kpoint_reduced"].shape == (
                len(ds.dimensions["kpoint"]), 3)
            first = [int(x) for x in ds["first_orbital"][:]]
            assert first[0] == 0 and first == sorted(first)
            assert len(first) == len(_LISTED) + 1
            assert np.allclose(ds["lead_mu_ev"][:],
                               [p["bias_v"] / 2, -p["bias_v"] / 2])
            assert (np.asarray(ds["lead_kt_ev"][:]) > 0).all()
            assert float(ds["device_eta_ev"][...]) >= 0
            assert "data_file_gamma" in ds.ncattrs()


def _held(data, parse):
    """A reading asked again while another reading of this process -- two
    requests of one server -- holds the file."""
    from molbuilder.parse.engines.tbtrans_nc import ReadingClaimed, kept_state
    seen: dict = {}

    def at(_k, _n):
        if not seen:
            seen["state"] = kept_state(data)
            try:
                parse(data, fresh=True)
            except ReadingClaimed as exc:
                seen["refused"] = str(exc)
    parse(data, fresh=True, progress=at)
    assert seen["state"].state == "being read"
    assert seen["state"].claim["alive"] is True
    assert f"process {os.getpid()}" in seen["refused"], seen


def _gone(data, parse):
    """A reading whose process ended in its first k-point: its claim stays,
    said gone, and the next reading takes it."""
    import subprocess
    import sys
    from molbuilder.parse.engines.tbtrans_nc import kept_state
    code = ("import os, sys\n"
            "from molbuilder.parse.engines.tbtrans_nc import "
            "TBTransNcFileParser as P\n"
            "P.parse(sys.argv[1], fresh=True,"
            " progress=lambda k, n: os._exit(9))\n")
    r = subprocess.run([sys.executable, "-c", code, str(data)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 9, r.stderr
    left = kept_state(data)
    assert left.state == "being read" and left.claim["alive"] is False
    assert "that process is gone" in left.to_wire()["said"]
    parse(data, fresh=True)


def _gone_beside_a_kept_reading(data, parse):
    """A reading again whose process ended in its first k-point, beside the
    reading kept before it: the kept one is still the file's, and the next
    asker answers it, removing the claim."""
    from molbuilder.parse.engines.tbtrans_nc import kept_state
    parse(data)
    assert kept_state(data).state == "kept"
    _gone(data, lambda _data, fresh: None)
    assert parse(data).kept


def _taken_over(data, parse):
    """A reading taken over by another: the first stops at its next k-point,
    the digest is the taker's."""
    from molbuilder.parse.engines.tbtrans_nc import ReadingClaimed
    seen: dict = {}

    def at(_k, _n):
        if not seen:
            seen["taker"] = parse(data, fresh=True, take_over=True)
    with pytest.raises(ReadingClaimed):
        parse(data, fresh=True, progress=at)
    assert not seen["taker"].kept


#: `model/parse.md` § 5e, *one reading of a data file at a time*: each case
#: ends with the file's reading kept and no claim or part left beside it.
_CLAIMS = {"held by a reading under way": _held,
           "left by a reading whose process is gone": _gone,
           "left beside a kept reading": _gone_beside_a_kept_reading,
           "taken over": _taken_over}


@pytest.mark.parametrize("case", list(_CLAIMS))
def test_one_reading_of_a_data_file_at_a_time(junction, tmp_path, case):
    """`model/parse.md` § 5e: a reading claims its data file; another asker
    is refused by name, saying whose reading it is; a claim whose process is
    gone on this host is taken by the next reading; a claim taken over stops
    its reading at its next k-point.  Each on a copy of a real point.  The
    silent failure: two readings writing one digest, or a point left
    unreadable by a reading that died."""
    import shutil
    from molbuilder.parse.engines.tbtrans_nc import (TBTransNcFileParser,
                                                     data_files, digest_of,
                                                     kept_state)
    from molbuilder.task import of as task_of
    label = task_of(junction.bundle).label
    point = tmp_path / "point"
    shutil.copytree(_point(junction, "transmission", _BIAS[0]), point)
    data = data_files(point, label)["unpolarized"]
    _CLAIMS[case](data, TBTransNcFileParser.parse)
    assert kept_state(data).state == "kept"
    digest = digest_of(data)
    beside = sorted(f.name for f in point.iterdir())
    assert [n for n in beside if n.startswith(digest.name)] \
        == [digest.name], beside


def test_the_report_draws_the_junction_in_the_user_order(junction, page,
                                                     monkeypatch):
    """`web/results.md` § 2.5, § 3; `model/atom-index.md` § 4.2, I1: the
    transport report draws the composed junction -- the engine's record, in
    TranSIESTA's order -- put back in the user order, the order its PDOS
    selections are named in, and says so: the viewer's notice names the
    order the file was in, and no line says its atoms are in the engine's
    order -- and the frame set the calculation cites drawn by the one
    frame-set card (§ 2.5).  Opened as a person opens it: the Results tab on
    the calculation's folder, by the sidebar's rows and Reload, its report
    chosen in the menu.  The silent failure: a drawing in TranSIESTA's
    order whose selections the PDOS door reads as yours; a report that does
    not say which frames it averaged."""
    from conftest import point_the_one_door_at
    from support.live_server import serve
    from support.sidebar import result_picked, results_on
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    task = (junction.from_pair.bundle / "task.json").resolve()
    with serve() as base:
        results_on(page, base, junction.from_pair.bundle)
        result_picked(page, str(task))
        page.locator("#inspector-host .transport-curves-card").wait_for(
            timeout=60000)
        page.wait_for_function(
            "() => [...document.querySelectorAll('.molviewer-notices')]"
            "      .some((n) => n.textContent.includes('put back in the user order'))",
            timeout=30000)
        notices = " ".join(page.locator(".molviewer-notices").all_inner_texts())
        assert "TranSIESTA's order" in notices, notices
        assert page.locator(".molviewer-order").is_hidden()
        _the_card_says_the_set(
            page.locator("#inspector-host .transport-frameset-card"), junction)


def test_each_chart_of_the_report_exports_what_it_draws(junction, page,
                                                        monkeypatch,
                                                        tmp_path):
    """`web/results.md` § 1.2, `model/datafiles.md` § 9.7: each chart of the
    transport report carries its own Export, and its file holds what the
    chart draws, held to the calculation's data file: T(E) at the frame
    shown, a curve each voltage, each the transmission of its point; the
    DOS, the device's total DOS of the point chosen; the I-V, the current at
    each voltage; the convergence card's SCF energy, its stage's rows --
    each file naming the chart and what was chosen.

    THE SILENT FAILURE: a file whose numbers are another voltage's or
    another stage's, or a chart that exports nothing."""
    import numpy as np
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import read_chart_data
    from molbuilder.task import bias_token
    from molbuilder.task import of as task_of
    from molbuilder.transport.datafile import data_file_path, read_data_file
    from support.live_server import serve
    from support.pages import chart_exported
    from support.sidebar import result_picked, results_on
    run = junction.from_pair
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    G = read_data_file(data_file_path(run.bundle,
                                      task_of(run.bundle).label))["groups"]

    def V(group):
        return {k: v["data"] for k, v in G[group]["variables"].items()}
    task = (run.bundle / "task.json").resolve()
    with serve() as base:
        results_on(page, base, run.bundle)
        result_picked(page, str(task))
        card = page.locator(".transport-curves-card")
        card.wait_for(timeout=60000)

        def chart(tab):
            card.get_by_role("tab", name=tab, exact=True).click()
            box = card.locator(".panel-tabpanel:not([hidden]) .plot-box")
            box.locator(".chart-export-open").wait_for(timeout=60000)
            return chart_exported(page, box, "NetCDF", tmp_path)

        def curves(path, group):
            """The file read back through its reader, and each curve of
            ``group``: its x and y up to its last point, and its name."""
            data = read_chart_data(path)
            v = data["groups"][group]["variables"]
            x_name = next(k for k in v if k not in (
                group, "curve", "curve_point", "curve_name", "curve_hidden"))
            out = []
            for k, y in enumerate(v[group]["data"]):
                n = int(np.isfinite(y).sum())    # the padding the fill
                out.append((v[x_name]["data"][k][:n], y[:n],
                            str(v["curve_name"]["data"][k]),
                            v["curve_hidden"]["data"][k] == 1))
            return data, out

        data, te = curves(chart("T(E)"), "transmission")
        assert (data["attrs"]["chart"], data["attrs"]["shown"]) == (
            "transmission", "task.json"), data["attrs"]
        chosen = data["attrs"]["chosen"]
        assert chosen["voltage_v"] in _BIAS, chosen
        # EACH VOLTAGE'S CURVE ITS POINT'S TRANSMISSION, one to one.
        at = {v: V(f"points/f000/{bias_token(v)}") for v in _BIAS}
        matched = sorted(next(v for v, p in at.items()
                              if np.allclose(y, p["transmission"])
                              and np.allclose(x, p["energy_ev"]))
                         for x, y, _name, _hidden in te)
        assert matched == sorted(_BIAS), [c[2] for c in te]

        path = chart("DOS")
        _, total = curves(path, "dos_total_per_ev")
        np.testing.assert_allclose(total[0][1],
                                   at[chosen["voltage_v"]]["dos_total_per_ev"])
        # THE LEADS' CURVES, drawn hidden, exported flagged hidden.
        _, leads = curves(path, "lead_spectral_dos_per_ev")
        assert leads and all(hidden for *_, hidden in leads), leads

        _, iv = curves(chart("I–V"), "current_a")
        summary = V("summary")
        biases = [float(b) for b in summary["bias_v"]]
        x, y = iv[0][0], iv[0][1]
        assert len(x), iv
        for v, i in zip(x, y):
            assert i == pytest.approx(
                summary["current_a"][0][biases.index(float(v))]), v

        # A STAGE THAT RUNS ONCE: its SCF energy, its stage alone chosen.
        conv = page.locator(".transport-conv-card")
        energy = conv.locator(".panel-tabpanel:not([hidden]) .plot-box").first
        data, scf = curves(chart_exported(page, energy, "NetCDF", tmp_path),
                           "scf_energy_ev")
        assert list(data["attrs"]["chosen"]) == ["stage"], data["attrs"]
        rows = V(f"stages/{data['attrs']['chosen']['stage']}")
        n = int(rows["scf_cycles"])
        np.testing.assert_allclose(
            np.sort(np.concatenate([y for _x, y, *_ in scf])),
            np.sort(rows["scf_energy_ev"][:n]))


def test_the_calculations_export_is_in_the_tabs_top_line(junction, page,
                                                        monkeypatch):
    """`web/results.md` § 1.1: the calculation's Export -- every result of
    it -- sits in the Results tab's top line, beside the folder and the
    kind, seen as the report opens; it
    downloads the data file from there; and a run of the calculation opened
    in the report's place shows the same calculation's Export.

    THE SILENT FAILURE (the user, 2026-11-16, "I don't see the button
    there"): the bar drawn in the report's own header, below the ladder --
    a screen down, never seen; or gone as a run of the calculation is
    opened, the calculation it lies in no longer exportable from it."""
    from conftest import point_the_one_door_at
    from support.live_server import serve
    from support.sidebar import result_picked, results_on
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    task = (junction.from_pair.bundle / "task.json").resolve()
    with serve() as base:
        results_on(page, base, junction.from_pair.bundle)
        result_picked(page, str(task))
        bar = page.locator(".results-status .export-bar")
        bar.wait_for(timeout=60000)
        seen = page.evaluate(
            "() => { const r = document.querySelector("
            "'.results-status .export-bar').getBoundingClientRect();"
            " return { top: r.top, bottom: r.bottom, screen: innerHeight,"
            " scrolled: scrollY }; }")
        assert seen["scrolled"] == 0 and seen["bottom"] <= seen["screen"], (
            f"the Export is not on the first screen as the report opens: "
            f"{seen}")
        with page.expect_download(timeout=120000) as got:
            bar.get_by_role("button", name="NetCDF", exact=True).click()
        assert got.value.suggested_filename.endswith(".transport.nc"), (
            got.value.suggested_filename)
        # ITS FLAG'S OWN BUTTON asks the NetCDF form with the flag: the
        # data file with each point's digest, one zip.
        with page.expect_download(timeout=120000) as got:
            bar.get_by_role("button",
                            name="NetCDF with DOS per orbital").click()
        assert got.value.suggested_filename.endswith(
            ".transport-netcdf.zip"), got.value.suggested_filename
        page.locator(".results-ladder-open[aria-pressed]").first.click()
        page.wait_for_function(
            "() => !document.querySelector('#inspector-host .transport-record')",
            timeout=30000)
        # A RUN OF THE CALCULATION shows its calculation's Export alike
        # (`web/results.md` § 1.1): the bar is the calculation's, not the
        # report's.
        page.locator(".results-status .export-bar").get_by_role(
            "button", name="NetCDF with DOS per orbital").wait_for(
                timeout=60000)
        # ...AND A FOLDER IN NO CALCULATION has none: the bar leaves with
        # the calculation.
        from support.sidebar import reload_from
        reload_from(page, junction.from_pair.bundle.parent)
        page.wait_for_function(
            "() => !document.querySelector('.results-status .export-bar')",
            timeout=30000)


# --------------------------------------------------------------------- #
#  The record (`engines/transport-results.md`)                           #
# --------------------------------------------------------------------- #

def test_the_record_is_the_sweeps_and_says_its_treatment(junction):
    """`engines/transport.md` § 2a.10, *The labelling rule*: the record names
    the treatment and the bias points -- a self-consistent sweep's, every
    voltage its own point.  The silent failure: a curve read as the stronger
    claim, its record not saying which it is."""
    rec = _record(junction)
    assert rec["treatment"] == "self-consistent"
    assert [p["bias_v"] for p in rec["points"]] == list(_BIAS)


def test_a_perfect_wire_conducts_one_quantum(junction):
    """The science the junction was chosen for: one orbital a site, one band
    through E_F, so T(E_F) = 1 and G = G0 · T(E_F) = G0 at equilibrium
    (`engines/transport-results.md` § 8; Landauer).  A ladder that ran end to
    end with a lead attached wrongly -- its self-energy on the wrong side,
    its levels off the device's E_F -- still draws a curve; this number is
    what tells the two apart."""
    zero = next(p for p in _record(junction)["points"] if p["bias_v"] == 0.0)
    assert zero["conductance_g0"] == pytest.approx(1.0, abs=0.02), zero


def test_a_points_current_is_the_junctions_total(junction):
    """TBtrans prints one spin channel's current; the record's is the
    junction's total -- twice the printed figure for a non-polarized point --
    with the printed figure beside it and the spin its own deck states
    (`engines/transport-results.md` § 10)."""
    points = _record(junction)["points"]
    assert [p["spin"] for p in points] == ["non-polarized"] * len(_BIAS)
    biased = [p for p in points if p["bias_v"] != 0.0]
    # THE FIGURES TBTRANS PRINTED, by channel: a non-polarized point's one,
    # its channel's name the data file's.
    assert all(list(p["printed_a"]) == ["unpolarized"] for p in points), points
    assert biased and all(p["printed_a"]["unpolarized"] for p in biased), points
    for p in points:
        assert np.isclose(p["current_a"], 2.0 * p["printed_a"]["unpolarized"]), p


@pytest.mark.parametrize("scenario, expected", [
    # ITS 0 V POINT FINISHED, NOT CONVERGED: no reference at any voltage.
    ("unconverged", {0.0: None, 0.2: None}),
    # ITS 0 V POINT FAILED, its 0.2 V never run: no reference.
    ("aborted", {0.0: None, 0.2: None}),
    # A DEVICE THAT RUNS ONCE ran at 0 V: its own reference.
    ("single", {0.0: 0.0}),
])
def test_the_bridges_charge_since_0v_is_taken_against_a_done_0v_point(
        junction, scenario, expected, tmp_path):
    """`engines/transport-results.md` § 8, *The device's charges*: D(V) − D(0 V)
    is measured against the frame's 0 V point only where that point is done
    -- its run finished and its SCF converged; one that failed or finished
    unconverged is no reference, and no voltage of its frame states one; 0 V
    itself states 0, and a device that runs once ran at 0 V and is its own.
    Read from the data file the export composes (`model/datafiles.md` § 9.1,
    ``device_d_change_from_0v_e``).  The silent failure: a change computed
    against a density that is not a result -- 0.051 e on the unconverged
    junction -- shown beside the voltage as one."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.transport.datafile import data_file_bytes, read_data_file
    from molbuilder.transport.record import collect_record
    calc = open_calculation(getattr(junction, scenario).bundle)
    name, data = data_file_bytes(calc, collect_record(calc, partial=True))
    (tmp_path / name).write_bytes(data)
    S = {k: v["data"] for k, v in read_data_file(tmp_path / name)["groups"]
         ["summary"]["variables"].items()}
    got = {float(v): S["device_d_change_from_0v_e"][0, b]
           for b, v in enumerate(S["bias_v"])}
    assert set(got) == set(expected), got
    for v, want in expected.items():
        if want is None:
            assert np.isnan(got[v]), (v, got)
        else:
            assert got[v] == want, (v, got)


# --------------------------------------------------------------------- #
#  A transmission in the Results tab, and how far it is (`web/results.md` #
#  § 2, § 2.5, § 3a; `execution/run-reports.md` § 2.2)                    #
# --------------------------------------------------------------------- #

#: Every transmission point: ``(calculation, frame, voltage)`` -- the sweep's
#: voltages, and the frame set's frames at each.
_TRANSMISSION_POINTS = ([("T", None, v) for v in _BIAS]
                        + [("F", f, v) for f in range(_N_FRAMES)
                           for v in _BIAS])

#: TBtrans's own lines for its loop are found through the family's one
#: table (`siesta_grammar` as `_G`, `model/parse.md` § 5d.5): where each falls
#: in the run's output and what it states.  The expected words are the
#: contract's.
#: A pass's words, as the contract names a pass (`model/parse.md` § 5d.5).
_PASS_WORDS = {"up": "spin up", "down": "spin down",
               "unpolarized": "unpolarized"}


def _progress_stated(line: str):
    """``(per cent done, seconds left)`` a TBtrans progress line states, or
    ``None`` for any other line."""
    m = _G.TBT_PROGRESS.match(line)
    if m:
        return _G.fortran_float(m.group(1)), _G.fortran_float(m.group(2))
    m = _G.TBT_INITIAL_ETA.match(line)
    return (0.0, _G.fortran_float(m.group(1))) if m else None


def _completed_in(line: str):
    """The seconds a pass's ``tbt: Completed in`` states, or ``None``."""
    m = _G.TBT_COMPLETED.match(line)
    return _G.fortran_float(m.group(1)) if m else None


def _passes_planned(lines):
    """The passes a TBtrans output says it will make, in the contract's
    words."""
    return [_PASS_WORDS[ch] for ch in next(filter(None, map(
        _G.tbt_channels, lines)))]


def _span(seconds: float) -> str:
    """A length of time under 90 s, as every page says one -- whole seconds
    (`web/ui-contract.md` § 4); this junction's TBtrans takes a fraction of
    one."""
    assert seconds < 90, seconds
    return f"{int(seconds + 0.5)}s"


def _transmission_point(junction, row):
    """``(calculation, folder, point)`` of a `_TRANSMISSION_POINTS` row --
    the point as its wire form names it, ``{frame, of, bias_v}``."""
    name, f, v = row
    if name == "T":
        return (junction.bundle, _point(junction, "transmission", v),
                {"frame": None, "of": None, "bias_v": v})
    return (junction.from_pair.bundle,
            _point(junction.from_pair, "transmission", v, frame=f),
            {"frame": f, "of": _N_FRAMES, "bias_v": v})


def _results_dir(junction, monkeypatch, folder):
    """The Results tab's answer for ``folder`` (`/api/results/dir`), the one
    door pointed at the junction's tree."""
    from conftest import point_the_one_door_at
    from support.road import served
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    got = served().get(
        f"/api/results/dir?path={folder}")
    assert got.status_code == 200, got.get_json()
    return got.get_json()


@pytest.mark.parametrize("row", _TRANSMISSION_POINTS,
                         ids=lambda r: f"{r[0]}-f{r[1]}-v{r[2]:g}")
def test_a_transmission_runs_folder_opens_its_report_at_its_point(
        junction, monkeypatch, row):
    """TBtrans writes no file a viewer reads on its own, so a transmission
    run's folder opens its calculation's report -- the description at the
    root, `task.json`, the registry's `transport-task` -- at the folder's
    point, its row sent whole for the menu to list first (`web/results.md`
    § 2).  The silent failure, measured on a real run 2026-10-16: the folder
    opened the progress log the wrapper writes at launch -- one preview
    frame, never updated by TBtrans -- and a transmission running for days
    showed a structure and no plot.  The folder and the one prep rendered
    the point's deck into say where they are (`project-layout.md` § 1.4a,
    invariant 6b): a folder prep made with no `calcdir.json` is read as *not
    marked*."""
    calc, folder, point = _transmission_point(junction, row)
    said = _results_dir(junction, monkeypatch, folder)
    assert Path(said["openable"]).resolve() == (calc / "task.json").resolve(), (
        said["openable"], said["attempts"])
    assert said["report"]["path"] == said["openable"], said["report"]
    assert said["report"]["parser"] == "transport-task", said["report"]
    assert said["point"] == point, said["point"]
    # WHERE THE FOLDER IS (`project-layout.md` § 1.4a, *Where am I*): a point
    # of the stage's run -- and its twin below the stage, the folder prep
    # rendered the point's deck into, a container that says so (invariant 6b).
    from molbuilder.jobset.naming import stage_home
    from molbuilder.paths import FIRST_ATTEMPT, attempt_dir
    from molbuilder.task import of as task_of
    home = stage_home(calc, task_of(calc), "transmission").dir
    rel = folder.relative_to(attempt_dir(home, FIRST_ATTEMPT)).as_posix()
    where = ("what", "role", "stage", "run", "trial", "point")
    assert {k: said["place"][k] for k in where} == {
        "what": "point", "role": "run", "stage": "05_transmission", "run": 0,
        "trial": None, "point": rel}, said["place"]
    prepared = _results_dir(junction, monkeypatch,
                            home / rel)["place"]
    assert {k: prepared[k] for k in where} == {
        "what": "point", "role": "container", "stage": "05_transmission",
        "run": None, "trial": None, "point": rel}, prepared


@pytest.mark.parametrize("row", _TRANSMISSION_POINTS,
                         ids=lambda r: f"{r[0]}-f{r[1]}-v{r[2]:g}")
def test_a_transmissions_records_say_its_loop_as_tbtrans_measured_it(
        junction, monkeypatch, row):
    """A finished transmission's run record says its loop as TBtrans measured
    it -- each pass named, with the time its ``Completed in`` states -- and
    no estimate: the estimate ends with its pass (`model/parse.md` § 5d.1b,
    § 5d.5; `web/results.md` § 3a).  The calculation's record keeps its
    passes' loop time on the point, summed -- the time a point still to come
    is judged by (`engines/transport-results.md` § 3).  The silent failures, measured on the
    junction's own runs 2026-10-16: a finished run's record still said it
    was 98 % done with 0 s left, and the points' loop times were read and
    dropped."""
    from support.replay import output_lines
    _calc, folder, point = _transmission_point(junction, row)
    lines = output_lines(folder)
    names = _passes_planned(lines)
    took = [s for s in map(_completed_in, lines) if s is not None]
    assert names and len(took) == len(names), (names, took)
    time = _results_dir(junction, monkeypatch,
                        folder)["record"]["computation"]["time"]
    assert time["progress"] == "completed: " + ", ".join(
        f"{w} ({i} of {len(names)}) in {_span(s)}"
        for i, (w, s) in enumerate(zip(names, took), start=1)), time
    assert "estimated_at" not in time, time
    calc = junction if row[0] == "T" else junction.from_pair
    mine = next(p for p in _record(calc)["points"]
                if (p["frame"], p["bias_v"]) == (point["frame"],
                                                 point["bias_v"]))
    assert mine["loop_elapsed_s"] == pytest.approx(sum(took)), mine


def test_a_transmission_stopped_in_its_loop_says_where_it_stopped(
        junction, monkeypatch):
    """A transmission stopped part way through its loop -- left in the
    background and stopped with the line its launch printed -- is failed,
    stopped before its end (`running-a-job.md` § 4.2), and says where its
    loop stopped, in the one sentence: its run record, its monitor's last
    [STATUS] line and the calculation's record of the point
    (`model/parse.md` § 5d.5; `run-reports.md` § 2.2;
    `engines/transport-results.md` § 3).  The silent failures: a stopped run
    still quoting its last estimate as if it went on, or said as
    finished."""
    from conftest import point_the_one_door_at
    from molbuilder.report_fields import pct_words
    from molbuilder.runs import run_of
    from support.road import served
    from support.replay import output_lines, status_lines
    stopped = junction.stopped
    folder = stopped.attempt("transmission")
    lines = output_lines(folder)
    assert not any(_completed_in(ln) is not None for ln in lines), (
        "TBtrans finished its loop before it was stopped")
    names = _passes_planned(lines)
    pct = [p for p, _s in filter(None, map(_progress_stated, lines))][-1]
    said = (f"stopped during {names[0]} (1 of {len(names)}) at "
            f"{pct_words(pct)} %")
    time = _results_dir(junction, monkeypatch,
                        folder)["record"]["computation"]["time"]
    assert time["progress"] == said, time
    assert "estimated_at" not in time, time
    last = status_lines(run_of(folder).file(".monitor.log"))[-1]
    assert "failed" in last and said in last, last
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    record = served().get(
        f"/api/transport/record?path={stopped.bundle}").get_json()["record"]
    point = next(p for p in record["failed"]
                 if p["attempt"] == str(folder.relative_to(stopped.bundle)))
    assert point["state"] == "failed", point
    assert "stopped before its end" in point["why"], point
    assert point["progress"] == {"said": said}, point


def test_a_job_left_running_is_listed_stopped_by_its_line_and_said_once(
        junction):
    """`job-system.md` § 6.0a: a run left in the background is listed by
    `molbuilder jobs status` while it goes -- its id, its process going, its
    member's run in the status door's words; the line its launch printed,
    `molbuilder jobs stop <id>`, typed at a terminal and answered yes, stops
    it, and the calculation's ledger says so; the next status says how it
    ended, once, and the one after lists it no more.  The silent failures:
    a run going for days that nothing on the machine lists, a stop that
    leaves the engine running, a job said running after its process went,
    and a list that grows with every job that ever ran."""
    from molbuilder.jobset import ledger
    from support.road import job_lines
    stopped = junction.stopped
    job = next(ln.split("molbuilder jobs stop", 1)[1].strip()
               for ln in stopped.said["launch transmission"].output
               .splitlines() if "molbuilder jobs stop" in ln)
    host, pid = job.rsplit("-", 1)
    left = f"{job}  run here on {host}, in the background, pid {pid} -- "
    run = "05_transmission/run-0"
    going = stopped.jobs["while it runs"]
    assert going.exit_code == 0, going.output
    mine = job_lines(going.output, job)
    assert mine and mine[0] == left + "its process is going", going.output
    assert any(ln.startswith(f"    transmission  {run}  running")
               for ln in mine), mine
    said = stopped.said["stop as its launch said"]
    assert "stop it? [y/N]" in said.output, said.output
    assert "stopped: SIGTERM to its process group" in said.output, said.output
    after = stopped.jobs["after its stop"]
    mine = job_lines(after.output, job)
    assert mine and mine[0] == left + "its process has ended", after.output
    assert any(ln.startswith(f"    transmission  {run}  failed -- stopped "
                             f"before its end") for ln in mine), mine
    assert mine[-1] == "  ended -- said once; its address is removed", mine
    assert not job_lines(stopped.jobs["again"].output, job), \
        stopped.jobs["again"].output
    lines = ledger.read(stopped.bundle)
    stop = [e for e in lines if e["verb"] == "jobs stop" and e["job"] == job]
    assert [(e["decision"], e.get("answer")) for e in stop] == [
        ("question", "yes"), ("stopped", None)], stop


def test_the_monitor_says_a_transmissions_loop_as_it_grows(junction,
                                                         tmp_path):
    """A transmission states no SCF row and no step: where it is, is
    TBtrans's account of its loop.  The monitor, shown the run's output as
    it grew -- from before its pass began, then a wake at each row's line --
    says it on its start line and on a [STATUS] line at each advance, the
    line every channel is sent, with the pass underway's share done and time
    left in the report's fields; and at the end, its process gone, how it
    ended beside it (`execution/run-reports.md` § 2.2, § 4.1a;
    `model/parse.md` § 5d.5).  The silent failures: a run going on for days
    whose monitor log says nothing after it began, a pass begun whose first
    estimate is hours away said as nothing, and one that ended still
    quoting the last estimate of its loop."""
    from molbuilder import monitor
    from support.replay import output_lines, replay, statuses
    folder = _point(junction, "transmission", _BIAS[0])
    lines = output_lines(folder)
    s = lines
    names = _passes_planned(s)
    data = next(i for i, ln in enumerate(s) if _G.TBT_DATA_FILE.match(ln))
    at = [i for i, ln in enumerate(s) if _progress_stated(ln)]
    done = next(i for i, ln in enumerate(s) if _completed_in(ln) is not None)
    k = int(next(filter(None, map(_G.TBT_KPOINTS.match, s))).group(1))
    # A TBtrans output holds its own contours alone.
    e = sum(int(m.group(1)) for m in map(_G.TBT_CONTOUR_POINTS.match, s) if m)
    # THE JUNCTION IS RESTRICTED (its setup): one pass.
    assert names == ["unpolarized"] and len(at) >= 2, (names, at)
    one = f"{names[0]} (1 of 1)"

    def estimate(i):
        pct, left = _progress_stated(s[i])
        return (f"{one}: {round(pct, 2):g} % done, about {_span(left)} left "
                f"(TBtrans's estimate)")

    completed = f"completed: {one} in {_span(_completed_in(s[done]))}"
    # THE ROWS, a wake each: the line the output reaches, what the summary
    # line says there, and the report's (done_pct, eta_s) -- the pass
    # underway's, none once it completed.
    rows = [(data + 1, f"{one}: begun, no estimate yet", (None, None)),
            (at[0] + 1, estimate(at[0]), _progress_stated(s[at[0]])),
            (at[1] + 1, estimate(at[1]), _progress_stated(s[at[1]])),
            (done + 1, completed, (None, None))]
    _there, watched, grow = replay(folder, tmp_path, data)
    for n, (to, words, fields) in enumerate(rows):
        st = monitor.run_monitor(watched, interval=1, watch_pid=0,
                                 max_ticks=1, sleep=lambda _, to=to: grow(to))
        if n == 0:
            start = next(ln for ln in watched.path(".monitor.log")
                         .read_text().splitlines() if "[MONITOR] start" in ln)
            assert (f"setting up its loop: {k} k-point"
                    f"{'' if k == 1 else 's'} × {e} energies, 1 pass "
                    f"({names[0]})") in start, start
        said = statuses(watched)
        assert len(said) == n + 1 and words in said[-1], said
        assert (st.done_pct, st.eta_s) == fields, (st.done_pct, st.eta_s)
    # THE END: the whole output, its process gone -- how it ended, as the
    # Results tab reads its files, beside its loop.
    grow(len(lines))
    monitor.run_monitor(watched, interval=1, watch_pid=999_999_999,
                        max_ticks=1, sleep=lambda _: None)
    end = statuses(watched)[-1]
    assert end.split("] [STATUS] ", 1)[1].startswith("finished"), end
    assert completed in end, end


def test_a_device_says_where_it_is_before_its_first_negf_row(junction,
                                                             tmp_path):
    """`model/parse.md` § 2b (`doing`), `running-a-job.md` § 4.2,
    `run-reports.md` § 2.2: a device spends its first stretch computing the
    leads' surface Green's functions and prints no SCF row there.  Shown
    the run's output as it grew, the monitor's status line and the run
    door's *running* detail say where it is in the same words -- which
    lead's function it is computing and the file's estimated size, the
    functions computed -- then the rows speak: a first point's periodic
    SCF, then the NEGF row's iteration.  The silent failure: Sol's device
    job 66108241 (2026-10-19), hours in that stretch with its row saying
    only *running*."""
    import re
    from molbuilder import monitor
    from molbuilder.parse.dirs.rundir import run_state_of
    from molbuilder.parse.engines.transiesta import scf_words
    from molbuilder.jobset.naming import stage_home
    from molbuilder.task import of as task_of
    from support.replay import output_lines, replay, statuses
    folder = _point(junction, "device", _BIAS[0])
    s = output_lines(folder)
    begun = [i for i, ln in enumerate(s) if _G.TS_GF_FOR.match(ln)]
    sized = [i for i, ln in enumerate(s) if _G.TS_GF_SIZE.match(ln)]
    done = [i for i, ln in enumerate(s) if _G.TS_GF_DONE.match(ln)]
    charge = next(i for i, ln in enumerate(s) if _G.TS_CHARGE_START.match(ln))
    row = next(i for i, ln in enumerate(s)
               if re.match(_G.SCF_ROW_ERE, ln) and "ts-" in ln.lower())
    assert len(begun) == 2 and len(sized) == 2 and len(done) == 2, (
        begun, sized, done)
    assert begun[0] < sized[0] < done[0] < begun[1] < done[1] < charge < row
    lead = _G.TS_GF_FOR.match(s[begun[1]]).group(1)
    m = _G.TS_GF_SIZE.match(s[sized[1]])
    size = f"{m.group(1)} {m.group(2)}"
    # A FIRST POINT'S PERIODIC ROWS come between the leads' files and the
    # charge line (`engines/transport-results.md` § 8): at the charge line the last
    # periodic row speaks.
    periodic = [i for i, ln in enumerate(s)
                if re.match(_G.SCF_ROW_ERE, ln) and "ts-" not in ln.lower()
                and i < charge]
    assert periodic and done[1] < periodic[0] < charge, (done, periodic, charge)
    k = int(s[periodic[-1]].split()[1])
    rows = [
        (sized[1] + 1, f"computing the {lead} lead's surface Green's "
                       f"function (estimated {size})"),
        (done[1] + 1, "the leads' surface Green's functions computed"),
        (charge + 1, scf_words(_G.SCF_PHASE_WORDS[_G.PHASE_PERIODIC], k)),
        (row + 1, scf_words(_G.SCF_PHASE_WORDS[_G.PHASE_NEGF], 1)),
    ]
    assert rows[-1][1] == f"{_G.SCF_PHASE_WORDS[_G.PHASE_NEGF]} SCF iteration 1"
    names = stage_home(junction.bundle, task_of(junction.bundle),
                       "device").names
    there, watched, grow = replay(folder, tmp_path, begun[0])
    for n, (to, words) in enumerate(rows):
        monitor.run_monitor(watched, interval=1, watch_pid=0, max_ticks=1,
                            sleep=lambda _, to=to: grow(to))
        said = statuses(watched)
        assert said and words in said[-1], (words, said)
        # THE RUN DOOR'S ONE SCAN, on the same folder, carries the same
        # words (`RunEnding.doing`, what its *running* detail says) -- the
        # replayed folder keeps the finished run's conclusion, so the state
        # read here is the finished run's; the words are the output's.
        st = run_state_of(there, names)
        assert st.endings[st.active_source].doing == words, (words, st)
    # THE END: the whole output, its process gone -- each SCF phase's
    # convergence in the run's words, as the SCF plot names it
    # (`RunEnding.phase_words`, `run-reports.md` § 2.2).
    grow(len(s))
    monitor.run_monitor(watched, interval=1, watch_pid=999_999_999,
                        max_ticks=1, sleep=lambda _: None)
    end = statuses(watched)[-1]
    assert f"{_G.SCF_PHASE_WORDS[_G.PHASE_NEGF]} yes" in end, end


def test_a_devices_own_contours_are_no_transmission_loop(junction, tmp_path):
    """A biased device prints its own contours in the words TBtrans prints
    its energies in -- ``ts:   line contour points = N`` -- and they are
    TranSIESTA's, never read as a transmission's loop (`model/parse.md`
    § 5d.5: only the ``>> TBtrans contour <<`` section's are TBtrans's).  The
    monitor, shown the junction's biased device point's output whole, says
    no loop on its start line.  The silent failure: every biased device's
    status line and messages saying it is setting up a transmission's
    loop."""
    from molbuilder import monitor
    from support.replay import output_lines, replay
    folder = _point(junction, "device", _BIAS[-1])
    lines = output_lines(folder)
    assert any(_G.TBT_CONTOUR_POINTS.match(ln) for ln in lines), (
        f"{folder}: the device states no contour points -- the row asks "
        f"nothing")
    _there, watched, _grow = replay(folder, tmp_path, len(lines))
    monitor.run_monitor(watched, interval=1, watch_pid=0, max_ticks=1,
                        sleep=lambda _: None)
    start = next(ln for ln in watched.path(".monitor.log").read_text()
                 .splitlines() if "[MONITOR] start" in ln)
    assert "its loop" not in start and "(1 of" not in start, start


#: What every surface says in a TranSIESTA device's force's place
#: (`model/parse.md` § 5d.6).
_NO_FORCES = ("TranSIESTA does not compute forces in this run (it says they "
              "are wrong), and so not the stress either")


def test_a_device_says_it_computes_no_forces_where_the_force_would_be(
        junction, monkeypatch, tmp_path):
    """TranSIESTA computes no forces on molbuilder's device -- its
    continued-fraction equilibrium contour switches them off whatever the
    deck asks -- and says so, *ALL FORCES AFTER TRANSIESTA HAS RUN ARE
    WRONG*; the stress is built from what it then zeroes.  So the device's
    run record and its monitor's closing line say it where the force would
    be, with no force and no stress (`model/parse.md` § 5d.6;
    `execution/run-reports.md` § 2.7).  The silent failure, the junction's
    own device 2026-10-16: *max force 0.0896 eV/Ang*, a number TranSIESTA
    says is wrong."""
    from molbuilder import monitor
    from support.replay import output_lines, replay, statuses
    folder = _point(junction, "device", _BIAS[0])
    verdict = _results_dir(junction, monkeypatch, folder)["record"]["verdict"]
    assert verdict.get("forces_not_computed") == _NO_FORCES, verdict
    assert not {"max_force_free_ev_ang", "max_force_held_ev_ang",
                "stress_voigt_kbar"} & set(verdict), verdict
    _there, watched, _grow = replay(folder, tmp_path,
                                    len(output_lines(folder)))
    st = monitor.run_monitor(watched, interval=1, watch_pid=999_999_999,
                             max_ticks=1, sleep=lambda _: None)
    closing = statuses(watched)[-1]
    assert _NO_FORCES in closing and "max force" not in closing, closing
    assert (st.max_force, st.max_force_held) == (None, None), st


def _on_the_results_tab(page, base, folder):
    """The Results tab bound to ``folder`` as a person binds it -- the
    sidebar's rows, then Reload (`support.sidebar.results_on`) -- once its
    file menu has chosen."""
    from support.sidebar import results_on
    results_on(page, base, folder)
    page.wait_for_function(
        "() => document.getElementById('results-file-picker-select')"
        "      .value !== ''", timeout=30000)


def _run_panel_rows(page) -> dict:
    """The Run panel's rows, label -> value."""
    return page.evaluate("""() => Object.fromEntries(
        [...document.querySelectorAll('#results-run-panel .rp-row')].map(
            (r) => [r.querySelector('.rp-key').textContent,
                    r.querySelector('.rp-val').textContent]))""")


def _as_js(n: float) -> str:
    """A number as the page prints it: JavaScript's, so ``-0`` is ``0``."""
    return "0" if n == 0 else f"{n:g}"


def test_the_results_tab_says_a_devices_forces_and_a_leads_stress(
        junction, page, monkeypatch):
    """`web/trajectory.md` § 2, `web/results.md` § 3a: opened on the device's
    point, the max-force plot's place holds the sentence that TranSIESTA
    computes no forces, and the Run panel's verdict says it where the force
    would be, with no force and no stress, its NEGF phase in the run's words;
    opened on a lead, the Run panel
    states the lead's largest force and its stress in the (x, y) plane --
    xx, yy and xy of the tensor its record keeps in SIESTA's Voigt order
    (xx, yy, zz, yz, xz, xy; `model/parse.md` § 5d.6).  The silent
    failures: the device's plot drawing forces TranSIESTA says are wrong;
    the stress read and shown nowhere."""
    from conftest import point_the_one_door_at
    from support.live_server import serve
    device = _point(junction, "device", _BIAS[0])
    lead = junction.attempt("electrode_L")
    verdict = _results_dir(junction, monkeypatch, lead)["record"]["verdict"]
    stress = verdict["stress_voigt_kbar"]
    assert len(stress) == 6 and "max_force_held_ev_ang" not in verdict, (
        verdict)
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    with serve() as base:
        _on_the_results_tab(page, base, device)
        # THE PLOT'S BOX comes with the trajectory viewer, mounted once the
        # menu has chosen the device's output.
        page.wait_for_function(
            """(s) => { const box = document.getElementById('force-plot');
                        return !!box && box.textContent === s; }""",
            arg=_NO_FORCES, timeout=60000)
        page.click("#results-run-panel .rp-toggle")
        rows = _run_panel_rows(page)
        assert rows.get("Forces") == _NO_FORCES, rows
        assert not {"Max force", "Stress in the (x, y) plane"} & set(rows), (
            rows)
        # ITS NEGF PHASE IN THE RUN'S WORDS, as the SCF plot names it
        # (`RunEnding.phase_words`, `model/parse.md` § 5d.6).
        converged = page.evaluate(
            """() => [...document.querySelectorAll('#results-run-panel .rp-row')]
                .filter((r) => r.querySelector('.rp-key').textContent
                               === 'Converged')
                .map((r) => r.querySelector('.rp-val').textContent)""")
        from molbuilder.parse.engines.siesta_grammar import (PHASE_NEGF,
                                                             SCF_PHASE_WORDS)
        assert any(c.startswith(SCF_PHASE_WORDS[PHASE_NEGF] + " SCF")
                   for c in converged), converged
        # THE LEAD, the tab re-pointed as a person does it -- the sidebar at
        # its folder, then *Reload from the sidebar's folder*
        # (`support.sidebar.reload_from`; `results.md` § 2.1: the tab keeps
        # its own folder); the panel stays open over its new record.
        from support.sidebar import reload_from
        reload_from(page, lead)
        page.wait_for_function(
            """() => [...document.querySelectorAll('#results-run-panel .rp-key')]
                .some((k) => k.textContent === 'Stress in the (x, y) plane')""",
            timeout=30000)
        rows = _run_panel_rows(page)
        # THE PAGE'S FOUR FIGURES (`run-panel.js`, `toPrecision(4)`).
        free = verdict["max_force_free_ev_ang"]
        force = _as_js(float(f"{free:.4g}"))
        assert rows.get("Max force") == f"{force} eV/Å on the free atoms", (
            rows)
        assert rows.get("Stress in the (x, y) plane") == (
            f"xx {_as_js(stress[0])} · yy {_as_js(stress[1])} · "
            f"xy {_as_js(stress[5])} kbar"), rows


def test_the_results_tab_opens_a_transmission_folder_at_its_point(
        junction, page, monkeypatch):
    """`web/results.md` § 2, § 3a: pointed at a transmission run's folder --
    the frame set's frame 1 at the second voltage -- the Results tab's menu
    lists the calculation's report first, chooses it, and opens it with the
    folder's point selected, its frame and its voltage (the I–V table's
    row); the header says it is the folder's result, its calculation's
    report, and does not flag it as a file outside the folder; the Run
    panel says the run's loop as its record states it (§ 3a, `model/parse.md`
    § 5d.5); and a point you pick in the report stays picked when a return
    to the tab reads the folder again.  The silent failures: the report
    opened at its first point -- frame 0, 0 V -- under a folder that ran
    another; the header saying the report is not in the folder; your pick
    undone each time you came back."""
    from conftest import point_the_one_door_at
    from support.live_server import serve
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    folder = _point(junction.from_pair, "transmission", _BIAS[1], frame=1)
    task = (junction.from_pair.bundle / "task.json").resolve()
    with serve() as base:
        _on_the_results_tab(page, base, folder)
        menu = page.evaluate("""() => {
            const s = document.getElementById('results-file-picker-select');
            return {chosen: s.value, first: s.options[0].value}; }""")
        assert Path(menu["first"]).resolve() == task, menu
        assert menu["chosen"] == menu["first"], menu
        page.wait_for_function(
            """([f, v]) => [...document.querySelectorAll(
                   '.transport-iv-row.is-selected')]
                 .some((r) => r.dataset.frame === f && r.dataset.bias === v)""",
            arg=["1", f"{_BIAS[1]:g}"], timeout=60000)
        # THE REPORT IS THE FOLDER'S OWN ANSWER, never flagged as a file
        # that is not in it (`results.md` § 2).
        flagged = page.evaluate("""() => document.getElementById(
            'results-current-file').classList.contains('is-diverged')""")
        header = page.inner_text("#results-current-file")
        assert not flagged and "its result is its calculation's report" \
            in header, header
        # THE RUN PANEL, opened: the run's loop in its record's words.
        page.click("#results-run-panel .rp-toggle")
        panel = page.inner_text("#results-run-panel")
        assert "TBtrans's loop" in panel \
            and "completed: unpolarized (1 of 1) in " in panel, panel
        # YOUR PICK, then a return to the tab: the folder read again, its
        # answer announced -- and the point you picked still the one shown.
        page.click('.transport-curves-card .panel-tab[data-tab="iv"]')
        page.click('.transport-iv-row[data-frame="0"][data-bias="0"]'
                   ' .transport-iv-pick')
        mine = """() => [...document.querySelectorAll(
            '.transport-iv-row.is-selected')]
            .some((r) => r.dataset.frame === '0' && r.dataset.bias === '0')"""
        page.wait_for_function(mine, timeout=30000)
        # THE TAB SHOWN AGAIN, as the browser says it: dispatched here,
        # because headless Chromium never changes a page's visibility nor
        # restores one from the back/forward cache (measured 2026-11-07,
        # `test_results_file_picker_e2e.py`).
        page.evaluate("""() => {
            window.__announced = 0;
            document.addEventListener(
                window.molbuilder.constants.EVENT_FILE_SELECTED,
                () => { window.__announced += 1; });
            document.dispatchEvent(new Event('visibilitychange')); }""")
        page.wait_for_function("() => window.__announced >= 1",
                               timeout=30000)
        assert page.evaluate(mine), "the rescan undid the point you picked"


# --------------------------------------------------------------------- #
#  A calculation that reuses this one (`engines/transport-reuse.md`)     #
# --------------------------------------------------------------------- #

#: The fitted window's range asked -- wider than the catalogue's, so the
#: transmission computes only what lies outside the finished grid.
_WIDER = (-3.0, 3.0)


@makes_a_real_run("module", "molbuilder-siesta")
def reused(junction, tmp_path_factory):
    """Calculations that reuse the finished one, `P/transport/T`, each made
    on the road as a person makes it (`engines/transport-reuse.md`): the
    same question, every group copied in; the voltage list widened, the
    device's and the transmission's done points taken over and the new one
    walked -- the transmission prepared while the device, prepared before
    it, has not launched; then that list narrowed, every group copied in;
    the window fitted wider, each transmission point computing the energies
    the finished one did not; the same window three times finer; the
    low-bias approximation, its 0 V results copied in, and its window
    fitted wider, the transmission that runs once sharing as its one point;
    the mode's frame set cited in place of the junction a calculation of
    one voltage ran, its device launched twice, the second warm; one
    geometry where a frame set ran, copied in; a calculation whose
    transmission was stopped, reused; and the Transport tab's describe of a
    calculation reused.  And what a folder that cannot be reused is refused
    with, a set whose frame 0 is another junction among them."""
    from support.road import served

    finished = "P/transport/T"
    out = {}

    def reusing(name, *flags, reuses=finished):
        """`molbuilder describe` of the calculation `P/transport/<name>`
        reusing ``reuses`` -- the finished one unless told another --
        ``flags`` typed beside it; what it said written down."""
        r = molbuilder("describe", "--calculation", "transport",
                       "--reuses", reuses, "--bundle",
                       f"P/transport/{name}", *flags)
        made = RealRun(tree=junction.tree,
                       bundle=junction.tree / "P" / "transport" / name)
        made.said["describe"] = Said(r.exit_code, r.output)
        assert r.exit_code == 0, r.output
        return made

    with road_at(junction.tree.parent, tmp_path_factory):
        # A SET WHOSE FRAME 0 IS ANOTHER JUNCTION: the mode's outer frame
        # taken out as a pair of its own, through the structure's doors.
        from molbuilder.workingcopy_structure import StructureCodec
        moved = "P/structure/moved.xyz"
        StructureCodec().write(_the_set(junction).frame_at(1),
                               junction.tree / moved)
        # REFUSED BEFORE ANYTHING IS WRITTEN.
        out["refused"] = {}
        for step, flags, folder in (
                ("not transport", ("--reuses", "P/optimization/J"), "P/transport/R1"),
                ("inside", ("--reuses", finished), f"{finished}/inner"),
                ("its label", ("--reuses", finished, "--name", "R"),
                 "P/transport/R3"),
                ("another junction", ("--reuses", finished, "--slot",
                                      f"junction={moved}"),
                 "P/transport/R4"),
                ("another engine", ("--reuses", finished, "--engine",
                                    "pyscf"), "P/transport/R5")):
            r = molbuilder("describe", "--calculation", "transport",
                           *flags, "--bundle", folder)
            out["refused"][step] = (Said(r.exit_code, r.output),
                                    (junction.tree / folder).exists())

        # THE SAME QUESTION: every group copied in.
        same = reusing("same")
        typed(same, "prep bare", "prep", "task")
        prepped(same, "prep", 1, 2, 3, at_once=True)
        taken(same, "status", "status")
        taken(same, "summarize", "summarize", "task")
        out["same"] = same

        # A CALCULATION OF ONE VOLTAGE, ITS DEVICE LAUNCHED TWICE, THE
        # SECOND WARM -- its newest device run's own record names the leads
        # alone, what it carries the seed's density too (`engines/transport-reuse.md` § 6, *At
        # prep*) -- then THE MODE'S FRAME SET IN PLACE OF ITS JUNCTION
        # (*A frame set of the same junction*): its frame 0 that junction,
        # one atom more held -- the seed and the leads copied in, frame 0's
        # points taken over at the first launch, the other frames walked.
        from support.road import described, group_words
        once = RealRun(tree=junction.tree, bundle=described(
            junction.tree, "P/transport/O", name="O", calculation="transport",
            structure=junction.cite, bias="0.0", psml_lib=None,
            execution={"mpi_np": 1, "omp_threads": 1}))
        set_by_the_person(once.bundle,
                          {"spin_treatment": "restricted"})
        leads = group_words(once.bundle, "seed", "electrode_L", "electrode_R")
        prepped(once, "prep seed and leads",
                stages=("seed", "electrode_L", "electrode_R"))
        taken(once, "launch seed and leads", "launch", "task", *leads,
              "--mode", "direct", "--foreground", "--yes")
        for rung in ("device", "transmission"):
            prepped(once, f"prep {rung}", stages=(rung,))
            for step in ((f"launch {rung}", f"launch {rung} again")
                         if rung == "device" else (f"launch {rung}",)):
                taken(once, step, "launch", "task", "--stage", rung,
                      "--mode", "direct", "--foreground", "--yes")
        out["once"] = once
        framed = reusing("framed", "--slot",
                           f"junction={junction.frame_set}",
                           reuses="P/transport/O")
        typed(framed, "prep bare", "prep", "task")
        prepped(framed, "prep", 1, 2, 3, at_once=True)
        for g in ("2", "3"):
            taken(framed, f"launch group {g}", "launch", "task", "--group",
                  g, "--mode", "direct", "--foreground", "--yes")
        taken(framed, "summarize", "summarize", "task")
        out["framed"] = framed

        # ONE GEOMETRY WHERE THE FINISHED CALCULATION RAN A FRAME SET: the
        # set's first frame -- the junction itself -- its results copied
        # in, re-laid, and nothing runs (`engines/transport-reuse.md` § 6, *A narrower question*).
        first = reusing("first", "--slot", f"junction={junction.cite}",
                          "--bias", "0.0", reuses="P/transport/framed")
        typed(first, "prep bare", "prep", "task")
        prepped(first, "prep", 1, 2, 3, at_once=True)
        taken(first, "summarize", "summarize", "task")
        out["first"] = first
        # ...AND WHERE IT RAN A FRAME SET AT EACH OF TWO VOLTAGES: the first
        # frame's points copied in, re-laid as this calculation's points.
        fone = reusing("fone", "--slot", f"junction={junction.cite}",
                         reuses="P/transport/F")
        typed(fone, "prep bare", "prep", "task")
        prepped(fone, "prep", 1, 2, 3, at_once=True)
        taken(fone, "summarize", "summarize", "task")
        out["fone"] = fone
        out["F"] = RealRun(tree=junction.tree,
                           bundle=junction.tree / "P" / "transport" / "F")

        # MORE VOLTAGES, SELF-CONSISTENT: the done points taken over.
        wider = reusing("wider", "--bias", "0.0,0.2,0.4",
                          "--no-low-bias-approximation")
        typed(wider, "prep bare", "prep", "task")
        prepped(wider, "prep", 1, 2, at_once=True)
        prepped(wider, "prep transmission", 3)
        for g, stage in ((2, "device"), (3, "transmission")):
            taken(wider, f"launch {stage}", "launch", "task", "--group",
                  str(g), "--mode", "direct", "--foreground", "--yes")
        taken(wider, "status transmission", "status", "transmission")
        taken(wider, "summarize", "summarize", "task")
        out["wider"] = wider

        # VOLTAGES OF BOTH SIGNS, the leads copied in and the device
        # prepared -- what its first launch walks is asked of its plan.
        signed = reusing("signed", "--bias", "0,0.2,0.4,-0.2,-0.4",
                           "--no-low-bias-approximation")
        prepped(signed, "prep", 1, 2, at_once=True)
        out["signed"] = signed

        # ...THAT LIST NARROWED AGAIN, reusing the wider one: a narrower
        # question, answered from the finished results -- every group
        # copied in at prep, nothing runs (`engines/transport-reuse.md` § 6, *A narrower question*).
        r = molbuilder("describe", "--calculation", "transport", "--reuses",
                       "P/transport/wider", "--bundle", "P/transport/narrow",
                       "--bias", "0.0,0.2", "--no-low-bias-approximation")
        assert r.exit_code == 0, r.output
        narrow = RealRun(tree=junction.tree,
                         bundle=junction.tree / "P" / "transport" / "narrow")
        typed(narrow, "prep bare", "prep", "task")
        prepped(narrow, "prep", 1, 2, 3, at_once=True)
        taken(narrow, "summarize", "summarize", "task")
        out["narrow"] = narrow

        # ...A COPY OF IT, ONE LEAD GIVEN A GROUP OF ITS OWN on Task setup's
        # Save (`web/task-setup.md` § 8): a group copied in, its members
        # changed -- what it means said, every way back naming the group as
        # it was copied in.
        def one_lead_alone(c):
            import json
            from support.road import read_request, save_both
            req = read_request(c.bundle)
            for name, n in (("electrode_R", 2), ("device", 3),
                            ("transmission", 4)):
                req["stages"][name]["group"] = n
            c.saved = save_both(c.bundle, json.loads(
                (c.bundle / "task.json").read_text()), req)
        out["one lead alone"] = copy_of(narrow, "one-lead-alone",
                                        one_lead_alone)

        # THE WINDOW FITTED WIDER: each point computes what the finished
        # one did not.
        fitted = reusing("fitted", "--window",
                           f"{_WIDER[0]:g},{_WIDER[1]:g}")
        typed(fitted, "prep bare", "prep", "task")
        prepped(fitted, "prep", 1, 2, 3, at_once=True)
        taken(fitted, "launch transmission", "launch", "task", "--group",
              "3", "--mode", "direct", "--foreground", "--yes")
        taken(fitted, "summarize", "summarize", "task")
        out["fitted"] = fitted

        # THE SAME WINDOW, THREE TIMES FINER: each point's new energies
        # between the finished ones, its deck's contours interleaved.
        finer = reusing("finer", "--window", "-2,2", "--finer", "3")
        prepped(finer, "prep", 1, 2, 3, at_once=True)
        taken(finer, "launch transmission", "launch", "task", "--group",
              "3", "--mode", "direct", "--foreground", "--yes")
        taken(finer, "summarize", "summarize", "task")
        out["finer"] = finer

        # THE LOW-BIAS APPROXIMATION -- the device and the transmission run
        # once, at 0 V: the finished 0 V results, copied in, and nothing
        # runs -- then its window fitted wider: the transmission that runs
        # once shares as its one point.
        lowbias = reusing("lowbias", "--low-bias-approximation")
        typed(lowbias, "prep bare", "prep", "task")
        prepped(lowbias, "prep", 1, 2, 3, at_once=True)
        taken(lowbias, "summarize", "summarize", "task")
        lowfit = reusing("lowfit", "--window",
                           f"{_WIDER[0]:g},{_WIDER[1]:g}",
                           reuses="P/transport/lowbias")
        typed(lowfit, "prep bare", "prep", "task")
        prepped(lowfit, "prep", 1, 2, 3, at_once=True)
        taken(lowfit, "launch transmission", "launch", "task", "--group",
              "3", "--mode", "direct", "--foreground", "--yes")
        taken(lowfit, "summarize", "summarize", "task")
        out["lowbias"], out["lowfit"] = lowbias, lowfit

        # A CALCULATION WHOSE TRANSMISSION WAS STOPPED IN ITS LOOP, reused:
        # what finished copied in, the transmission computed here, its
        # newest run's state named (`engines/transport-reuse.md` § 2, *Which of O's results*).
        again = reusing(
            "again",
            reuses=junction.stopped.bundle.relative_to(junction.tree)
            .as_posix())
        typed(again, "prep bare", "prep", "task")
        out["again"] = again

        # A RUNG OF POINTS PREPARED, ITS ENERGY POINTS CHANGED BEFORE ITS
        # FIRST LAUNCH, on Task setup's Save: `status` says it
        # (`job-system.md`, *The task*, *Changed since prepared*).
        from support.road import (description_with_overrides, read_request,
                                  save_both)
        edited = reusing("edited", "--window", "-2,2", "--finer", "3")
        prepped(edited, "prep", 1, 2, 3, at_once=True)
        r = save_both(edited.bundle, description_with_overrides(
            edited.bundle, {"transmission": {"transmission_n_points": 7}}),
            read_request(edited.bundle))
        assert r.status_code == 200, r.get_json()
        out["edited"] = edited

        # THE TRANSPORT TAB'S DESCRIBE of the finished calculation's folder.
        client = served()
        page = junction.tree / "P" / "transport" / "page"
        page.mkdir()
        a = client.get(f"/api/transport/describe_attempt?path={finished}&engine=siesta")
        # THE SHARED PANEL AS THE PAGE SENDS IT: an extension's shared
        # values are the finished calculation's, every field locked and
        # never collected (`formSchema.collectForm`) -- nothing.
        sch = client.get(f"/api/transport/schema?engine=siesta&surface=shared"
                         f"&reuses={finished}").get_json()["schema"]
        shared = {f["name"]: f.get("value") for sec in sch["sections"]
                  for f in sec["fields"] if not f.get("locked")}
        body = dict(
            engine="siesta", name="page", junction=a.get_json()["citation"],
            reuses=finished, bias=[0.0, 0.2], low_bias_approximation=False,
            dest=str(page), stages={}, shared=shared)
        d = client.post("/api/transport/describe", json=body)
        out["page"] = (a.get_json(), d.status_code, d.get_json(), page)
        # ...AND WHAT AN EXTENSION KEEPS: the surfaces it draws, and what
        # its describe refuses, into a folder that stays empty.
        locks = {}
        for surface, rung in (("shared", None), ("rung", "seed"),
                              ("rung", "electrode_L"), ("rung", "device"),
                              ("rung", "transmission")):
            got = client.get(
                f"/api/transport/schema?engine=siesta&surface={surface}"
                + (f"&rung={rung}" if rung else "")
                + f"&reuses={finished}").get_json()
            fields = [f for sec in got["schema"]["sections"]
                      for f in sec["fields"]]
            ours = [f for f in fields
                    if (f.get("locked") or {}).get("of") == "T"]
            locks[rung or surface] = {
                "locked": sum(1 for f in fields if f.get("locked")),
                "ours": len(ours), "fields": len(fields),
                # A FIXED VALUE DRAWN BLANK where the run had one.
                "blank": [f["name"] for f in ours
                          if f["locked"]["value"] is None
                          and f.get("default") is not None],
                # WHAT THE WAY OUT CARRIES: each value, whose it is, and
                # whether anybody gave it one.
                "chosen": {f["name"]: (f["locked"]["chosen"],
                                       f["locked"]["blank"], f.get("source"),
                                       "value" in f) for f in ours}}
        kept = junction.tree / "P" / "transport" / "kept"
        kept.mkdir()
        refusals = {}
        # EACH AS THE PAGE SENDS IT -- the body above, its voltages and their
        # treatment stated -- with the one change the row names: a kept
        # value, the rename, no voltage, a value the shared panel does not
        # carry.
        swapped = not json.loads((junction.bundle / "task.json").read_text()
                                 ).get("swap_electrodes", False)
        for step, change in (("a seed value", {"stages": {"seed": {
                                 "mixing_weight": 0.31}}}),
                             ("a shared value", {"shared": {
                                 "mesh_cutoff": 310}}),
                             ("its rename", {"swap_electrodes": swapped}),
                             ("no voltage", {"bias": []}),
                             ("a value the shared panel does not carry",
                              {"shared": {"mixing_weight": 0.31}})):
            r = client.post("/api/transport/describe",
                            json={**body, "dest": str(kept), **change})
            refusals[step] = (r.status_code, r.get_json().get("error"),
                              [f.get("where") for f in
                               r.get_json().get("findings") or []])
        # ...AND WHAT A REQUEST LEAVES OUT IS THE FINISHED CALCULATION'S:
        # the plan alone, asked with the device's and the transmission's
        # own values as their tabs hold them -- the voltages, their
        # treatment, the junction and the rename left out; then with a
        # voltage more and no treatment.
        own_tabs = {s["name"]: s.get("overrides", {}) for s in json.loads(
            (junction.bundle / "task.json").read_text())["stages"]
            if s["name"] in ("device", "transmission")}
        left_out = {}
        for step, more in (("everything", {}),
                           ("the treatment", {"bias": [0.0, 0.2, 0.4]})):
            r = client.post("/api/transport/describe", json={
                "engine": "siesta", "reuses": finished, "plan": True,
                "stages": own_tabs, **more})
            left_out[step] = (r.status_code, r.get_json())
        out["kept"] = (locks, refusals, kept)
        out["left out"] = left_out

        # TASK SETUP'S SAVE OF AN EXTENSION, each on a copy: a value of a
        # rung it keeps, saved before its first prep -- written, and the
        # plan then prepares that group here ...
        def seed_saved(c):
            c.saved = save_both(c.bundle, description_with_overrides(
                c.bundle, {"seed": {"mixing_weight": 0.31}}),
                read_request(c.bundle))
            typed(c, "prep bare", "prep", "task")
        out["seed saved"] = copy_of(RealRun(tree=junction.tree, bundle=page),
                                    "seed-saved", seed_saved)

        # ...and its rename flipped once its groups were copied in --
        # written; the junction its runs ran on is never replaced.
        def renamed(c):
            made = json.loads((c.bundle / "task.json").read_text())
            made["swap_electrodes"] = not made.get("swap_electrodes", False)
            c.saved = save_both(c.bundle, made, read_request(c.bundle))
            prepped(c, "prep", 1, 2, 3, at_once=True, taken=False)
        out["renamed"] = copy_of(narrow, "renamed", renamed)
    out["finished"] = junction
    return out


def _copied_in(plan: str) -> list:
    """The groups a plan says are copied in, each by its own line --
    `group N  <members>  copied in`, or `would be copied in` before anything
    is written (`engines/transport-reuse.md` § 7, *The manifest*) -- never a
    count of the words, which a group prepared here may say of a stage it
    takes inputs from."""
    import re
    return [int(m.group(1)) for m in re.finditer(
        r"^\s*group (\d+)  .*  (?:would be )?copied in$", plan, re.M)]


def _runs_of(made, stage):
    """Every run of ``stage``, oldest first, as the status door lists them,
    each its folder (`RealRun.attempt`)."""
    return [made.attempt(stage, n)
            for n in stage_status(made.bundle, stage).attempts]


def _resolves(bundle, said) -> bool:
    """A ``<file> from <run>`` line the status door states
    (`runrecord.gathered_said`): the file is in that run's folder of this
    calculation."""
    fn, _, ref = said.partition(" from ")
    return (Path(bundle) / ref / fn).is_file()


def test_a_group_copied_in_regrouped_names_the_group_it_was_copied_in_as(
        reused):
    """`web/task-setup.md` § 8, `job-system.md`, *The task*: a group copied
    in from the finished calculation -- the seed and both leads, one job --
    its second lead then given a group of its own on Task setup's Save,
    which writes it: Save says what it means, and every way back names the
    group as it was copied in, by the number prep gave its job and the
    members it ran with.  THE SILENT FAILURE: one sentence naming two
    groups -- *start group 1 (seed, electrode_L, electrode_R) from the
    beginning -- … the prep that copied group 2 (electrode_R) in* -- the
    second the job request's number now, which names another group."""
    saved = reused["one lead alone"].saved
    assert saved.status_code == 200, saved.get_json()
    words = " ".join(" ".join(saved.get_json()["ran"]).split())
    assert "the prep that copied group 1 (seed, electrode_L, electrode_R) " \
        "in from" in words, words
    assert "the prep that copied group 2" not in words, words


def test_a_folder_that_cannot_be_reused_is_refused_before_anything_is_written(
        reused):
    """`engines/transport-reuse.md` § 3, *Describing it*: refused before
    anything is written -- a folder that is not a transport calculation's, a
    new folder inside the finished calculation, as a folder inside any
    calculation's is (`execution/project-layout.md` § 7, invariant 2a),
    each named by its address from
    the projects root (`execution/job-system.md` § 5.1: *"Every path is an
    address from the projects root"*; 2.65.3) -- a flag naming what the
    finished calculation fixes, its label -- another engine than the one it
    ran on, naming both (*The engine is the finished calculation's*:
    *"another engine than the finished calculation's is refused, naming
    both"*; 2.65.3) -- and, *A frame set of the same junction*, a set whose
    frame 0 is not the junction it ran.  THE SILENT FAILURE: a calculation
    that can never reuse what it names -- another kind, another engine,
    another junction -- written as if it would, or one written inside the
    finished calculation, which every later prep then writes into."""
    for step, words in (("not transport", "is not a transport calculation"),
                        ("inside", "P/transport/T/inner is inside the "
                                   "calculation P/transport/T"),
                        ("its label", "the label is the finished "
                                      "calculation's"),
                        ("another junction", "P/structure/moved.xyz: its "
                                             "first frame is not the junction "
                                             "T ran"),
                        ("another engine", "engine 'pyscf': T ran on "
                                           "siesta")):
        said, written = reused["refused"][step]
        assert said.exit_code != 0 and words in said.output, (step, said)
        assert not written, step


#: A QUESTION THE FINISHED RESULTS ANSWER (`engines/transport-reuse.md` § 6, *A group copied in*,
#: *A narrower question*): the calculation, the one it reuses, the voltages
#: it asks, where the finished calculation's newest run holds the first
#: result it takes ("" -- the same folders, every run copied whole), and
#: what that run holds that it does not ask.
_ANSWERED = [
    ("same", "finished", [0.0, 0.2], "", ()),
    ("narrow", "wider", [0.0, 0.2], "", ("0.4 V",)),
    ("first", "framed", [0.0], "f000",
     ("frame 2 of 3 · 0 V", "frame 3 of 3 · 0 V")),
    ("fone", "F", [0.0, 0.2], "f000",
     ("frame 2 of 3 · 0 V", "frame 3 of 3 · 0.2 V")),
    ("lowbias", "finished", [0.0], "v0", ("0.2 V",)),
]


@pytest.mark.parametrize("name, finished, bias, at, unasked", _ANSWERED,
                         ids=[row[0] for row in _ANSWERED])
def test_a_question_the_finished_results_answer_is_copied_in(
        reused, name, finished, bias, at, unasked, monkeypatch):
    """`engines/transport-reuse.md` § 6, *A group copied in* and *A narrower question* (the user,
    2026-10-25: "One rule: reuse completes"; "when citing a multi frame
    calculation, first frame result is used ... same checking for validate
    if this reuse is correct should still be in place"): the same question,
    fewer voltages, one geometry where a frame set ran -- at one voltage and
    at two -- and the low-bias approximation where the finished calculation
    ran voltages self-consistently.  The plan says every group is copied in
    and names what the copy holds that is not asked; nothing runs.  In the
    same folders every run is copied whole under its own name; otherwise
    the asked results are re-laid where this calculation keeps them, a run
    of points stamped a container.  Each result names the one it is a copy
    of, one hop; what each was given is a file of this calculation -- the
    transmission's device the device's result at its own point -- and the
    record holds the voltages asked, each the finished result, copied.  Its
    describe wrote the three statement files alone, and its first prep took
    the junction the finished calculation ran and its pseudopotentials
    (*Describing it*, 2.65.4).  The silent failures: a copy whose record of
    its inputs is lost -- a launch again sends the engine without the leads'
    files, a later calculation reusing it takes nothing over -- and a first
    prep that writes a junction other than the one the finished calculation
    ran (another frame, order or partition), or that leaves out a
    pseudopotential its runs read."""
    from molbuilder import calcdirs
    from molbuilder.runs import folder_answer
    from molbuilder.task import of as task_of
    from molbuilder.transport.stages import TRANSPORT_STAGES
    made, theirs = reused[name], reused[finished]
    bare = made.said["prep bare"].output
    assert _copied_in(bare) == [1, 2, 3], bare
    # EVERY RESULT OF THE RUNS IT TAKES FINISHED: nothing to warn of.
    assert "warning:" not in bare, bare
    for words in unasked:
        assert words in bare, bare
    if unasked:
        assert (": not asked here -- left behind)" if at
                else ": not asked here -- copied with it, never read)") \
            in bare, bare
    label = task_of(made.bundle).label
    where = theirs.bundle.relative_to(theirs.tree).as_posix()
    # ITS DESCRIBE WROTE THE THREE STATEMENT FILES; ITS FIRST PREP TOOK THE
    # JUNCTION THE FINISHED CALCULATION RAN -- its frame 0, by the one
    # comparison an extension's junction is held to (`frame_set_refusal`),
    # and, citing the same junction, the whole record by the one comparison
    # two junctions are compared by -- and THE PSEUDOPOTENTIALS ITS RUNS
    # READ, byte for byte (`engines/transport-reuse.md` § 3, *Describing it*; 2.65.4).
    if "describe" in made.said:
        _head, files, _first = _described_as_printed(made.said["describe"])
        assert sorted(files) == sorted([f"{label}.template.toml",
                                        "task.json", "job-request.json"]), \
            made.said["describe"].output
    from molbuilder.runfiles import PSEUDO_DIR
    from molbuilder.transport.compose import (junction_difference,
                                              read_provenance,
                                              recorded_junction)
    from molbuilder.transport.reuse import frame_set_refusal
    ours = recorded_junction(made.bundle).structure
    ran = recorded_junction(theirs.bundle).structure
    assert frame_set_refusal(ran, ours, name=theirs.bundle.name,
                             citation=name) is None
    if (read_provenance(made.bundle)["citation"]
            == read_provenance(theirs.bundle)["citation"]):
        assert junction_difference(ran, ours) is None
    for psml in sorted((theirs.bundle / PSEUDO_DIR).glob("*.psml")):
        assert ((made.bundle / PSEUDO_DIR / psml.name).read_bytes()
                == psml.read_bytes()), psml.name

    def one_hop(status, folder):
        """What a copy of the finished result in ``folder`` names: the
        computation it holds -- where the finished calculation took it
        over, the point that computed it (its run's index's
        ``taken_from``) -- or its own copy's origin, else the result
        itself."""
        row = next((p for p in status.points if p["folder"] == folder), {})
        return (row.get("taken_from") or row.get("copied_from")
                or f"{where}/{status.dir}/{folder}")
    # EACH STAGE AS `jobset status` READS IT, here and in the finished one.
    mine = {st: stage_status(made.bundle, st) for st in TRANSPORT_STAGES}
    for stage, here in mine.items():
        ran = stage_status(theirs.bundle, stage)
        if at and stage in ("device", "transmission"):
            # RE-LAID as this calculation's run 0, opened by the Results tab
            # as its layout says: a run of points a container.
            assert here.attempts == [0], here.attempts
            role = folder_answer(made.bundle / here.dir / here.attempt)[
                "place"]["role"]
            assert role == ("container" if here.points else "run"), role
            if not here.points:
                assert here.copied_from == one_hop(
                    ran, f"{ran.attempt}/{at}"), here.copied_from
            for p in here.points:
                theirs_at = f"{ran.attempt}/{at}/{p['folder'].split('/', 1)[1]}"
                assert p["copied_from"] == one_hop(ran, theirs_at), p
        else:
            # COPIED WHOLE, every run under its own name, one hop.
            assert here.attempts == ran.attempts, (here.attempts,
                                                   ran.attempts)
            assert here.copied_from == (ran.copied_from or (
                f"{where}/{ran.dir}/{ran.attempt}")), here.copied_from
        # WHAT IT WAS GIVEN, each a file of this calculation.
        lines = here.gathered + [t for p in here.points for t in p["took"]]
        assert all(_resolves(made.bundle, ln) for ln in lines), (stage, lines)
        # ITS STAGE FOLDER IS ONE, as every folder prep makes below the
        # calculation (`project-layout.md` invariant 6b) -- a member copied
        # whole that runs once opening no run of its own here.
        assert calcdirs.where(made.bundle / here.dir).what == \
            calcdirs.STAGE, stage
    assert mine["device"].gathered, mine["device"].gathered
    # ...AND TASK SETUP NAMES EACH COPY, each by its folder (`web/task-setup.md`
    # § 3, *A group copied in*): every run the Results ladder lists of each
    # stage -- every one of them a copy here -- not the newest alone.
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.runstatus import every_run
    from conftest import point_the_one_door_at
    from support.road import served
    point_the_one_door_at(made.tree.parent, monkeypatch.setenv)
    ladder = served().get(
        f"/api/task-setup/folder?dir={made.bundle}").get_json()["ladder"]
    tab = {r["stage"]: r["copied"] for r in ladder["stages"]}
    for stage, here in mine.items():
        runs = every_run(open_calculation(made.bundle), here)
        assert runs and all(r["copied_from"] for r in runs), (stage, runs)
        # EACH RUN, said as the ladder says it -- never a point of one
        # (`job-system.md` § 5.4).
        assert sorted((c["dir"], c["copied_from"], c["said"])
                      for c in tab[stage]) == sorted(
            (r["dir"], r["copied_from"], r["copied_said"]) for r in runs
            if r["copied_said"]), (stage, tab)
    # THE TRANSMISSION GIVEN THE DEVICE'S RESULT AT ITS OWN POINT.
    device, transmission = mine["device"], mine["transmission"]
    if transmission.points:
        for p, d in zip(transmission.points, device.points):
            assert (f"{label}.TS.HSX from {device.dir}/{d['folder']}"
                    in p["took"]), (p, d)
    else:
        assert (f"{label}.TS.HSX from {device.dir}/{device.attempt}"
                in transmission.gathered), transmission.gathered
    # THE RECORD: the voltages asked, each the finished result, copied.
    def by_point(run):
        return {((p.get("frame") or 0), p["bias_v"]): p
                for p in _record(run)["points"]}
    here, there = by_point(made), by_point(theirs)
    assert sorted(v for _f, v in here) == bias, here.keys()
    for key, point in here.items():
        assert point.get("copied_from"), point
        assert point["transmission"] == there[key]["transmission"], key
        assert point["current_a"] == there[key]["current_a"], key


def test_a_result_that_did_not_finish_is_computed_here_and_named(reused):
    """`engines/transport-reuse.md` § 2, *Which of O's results can be used*, and § 9, *What is never
    copied* (the user, 2026-10-25: "newest, must be finished ... only
    finished ones will guarantee the correct result"): a calculation
    reusing one whose transmission was stopped in its loop -- the seed, the
    leads and the device copied in; the transmission prepared here, the
    plan naming its newest run and that it failed; no older run stands in;
    and the plan warns of the result short of done, how it ended, and
    that it can mean a problem in the physics or in the parameter choices
    (*The manifest*; the user, 2026-10-25).  The silent failure: a result
    that never finished copied in as if it had."""
    bare = reused["again"].said["prep bare"].output
    assert _copied_in(bare) == [1, 2], bare
    # THE PLAN'S LINE for group 3 -- not the list of the groups it offers.
    (line,) = [ln for ln in bare.splitlines()
               if ln.lstrip().startswith("group 3  ")
               and "prepared here -- " in ln]
    assert "failed" in line \
        and "S-stopped-in-its-loop/05_transmission/run-0" in line, line
    (warned,) = [ln.strip() for ln in bare.splitlines()
                 if ln.strip().startswith("warning:")]
    assert warned.startswith("warning: S-stopped-in-its-loop/"
                             "05_transmission/run-0 holds a result short "
                             "of done") \
        and "stopped before its end" in warned \
        and "a problem in the physics or in the parameter choices" \
        in warned, warned


def test_a_frame_set_of_the_same_junction_takes_over_frame_0(reused):
    """`engines/transport-reuse.md` § 5, *A frame set of the same junction*: the mode's set cited in
    place of the junction O ran -- its frame 0 that junction, its held set
    larger -- is the calculation's junction, every frame, its label O's; the
    seed and both leads are copied in; at their first launch the device and
    the transmission take over O's point on frame 0 and walk every other
    frame's -- O's device launched twice, the second warm, so what its
    newest run carries, not its own record alone, is what the point was
    given (*At prep*) -- each point taken over naming the point of O that
    computed it, in its run's index (`taken_from`), the one record; the
    record holds a point per frame, frame 0's taken over from O.  The set is
    checked at describe, which says so, and again at the
    first prep, which writes it here (2.65.4).  THE SILENT FAILURE: a frame
    set's frame 0 not taken over, or its other frames copied from a junction
    they are not."""
    from molbuilder.parse.sidecars.transport import TransportRecordFileParser
    from molbuilder.runpoints import taken_from
    from molbuilder.runrecord import read_copied_from, read_gathered_from
    from molbuilder.task import of as task_of
    from molbuilder.transport.compose import read_provenance, recorded_junction
    from molbuilder.calculation import open as open_calculation
    from molbuilder.transport.rung import frames_had
    from molbuilder.transport.stages import described_points
    framed, once, junction = (reused["framed"], reused["once"],
                              reused["finished"])
    label = task_of(once.bundle).label
    # WHAT THE CASE IS: the set holds more atoms than the junction O ran,
    # and O's newest device run gathered the leads alone, its first the
    # seed's density with them.
    ran = recorded_junction(once.bundle).structure.restored()
    assert set(_the_set(junction).label(FROZEN_LABEL)) > set(ran.label(FROZEN_LABEL))
    first, newest = _runs_of(once, "device")
    assert f"{label}.DM" in [fn for _r, fn in read_gathered_from(first)]
    assert f"{label}.DM" not in [fn for _r, fn in read_gathered_from(newest)]
    assert ("the junction is P/structure/frames.xyz, its "
            f"{_N_FRAMES} frame(s); its first frame is the first frame O ran"
            ) in framed.said["describe"].output
    task = task_of(framed.bundle)
    assert task.slots["junction"] == junction.frame_set
    assert task.label == label
    assert read_provenance(framed.bundle)["citation"] == junction.frame_set
    assert recorded_junction(framed.bundle).structure.n_frames == _N_FRAMES
    for stage in ("seed", "electrode_L", "electrode_R"):
        for r in _runs_of(framed, stage):
            assert read_copied_from(r) == (
                f"P/transport/O/{r.parent.name}/{r.name}"), r
    for stage in ("device", "transmission"):
        theirs = _runs_of(once, stage)[-1]
        run = _runs_of(framed, stage)[0]
        assert read_copied_from(run) is None, run
        points = described_points(task, stage, frames=frames_had(
            open_calculation(framed.bundle)))
        assert len(points) == _N_FRAMES, points
        for pt in points:
            got = taken_from(run, pt.rel)
            assert (got.startswith(f"P/transport/O/{theirs.parent.name}/")
                    if pt.frame == 0 else got is None), (stage, pt, got)
            assert read_copied_from(run / pt.rel) is None, (stage, pt)
    rec = TransportRecordFileParser.parse(
        framed.bundle / f"{label}.transport.json").payload
    assert sorted(p["frame"] for p in rec["points"]) == list(range(_N_FRAMES))
    for p in rec["points"]:
        assert bool(p.get("taken_from")) == (p["frame"] == 0), p


def test_more_voltages_take_the_finished_points_over(reused):
    """`engines/transport-reuse.md` § 6, *At prep*, and § 10, *What it gives*: more voltages, self-
    consistent -- the seed and both leads copied in; at its first launch
    each rung of points takes over the finished calculation's done points,
    the same calculation given the same inputs, and walks the new voltage
    from the closest converged one before it; each point taken over names
    the finished point in its run's index (`taken_from`), the one record;
    the ledger's launch keeps the walk's words.  THE SILENT
    FAILURE: a point the finished calculation computed the same run again,
    or one taken over that names no finished point -- its result's
    provenance lost."""
    import json
    from molbuilder.jobset import ledger
    from molbuilder.runpoints import taken_from
    from molbuilder.runrecord import read_copied_from
    wider, finished = reused["wider"], reused["finished"]
    # THE FINISHED CALCULATION'S NEWEST RUN of each rung -- its device was
    # launched again cold, so its newest is not its first.
    newest = {stage: _runs_of(finished, stage)[-1]
              for stage in ("device", "transmission")}
    shown = {stage: f"T/{r.parent.name}/{r.name}"
             for stage, r in newest.items()}
    bare = wider.said["prep bare"].output
    for stage in ("device", "transmission"):
        assert (f"{stage}: takes over 0 V, 0.2 V from {shown[stage]}; walks "
                f"0.4 V") in bare, bare
    # ...AND SO WHEN THE TRANSMISSION IS PREPARED while the device, prepared
    # by the prep before, has not launched: its points as they will be.
    later = wider.said["prep transmission"].output
    assert (f"transmission: takes over 0 V, 0.2 V from "
            f"{shown['transmission']}; walks 0.4 V") in later, later
    device = wider.said["launch device"].output
    assert f"takes over 0 V, 0.2 V from {shown['device']}" in device
    assert "runs 0.4 V (from 0.2 V's T.TSDE)" in device
    walks = {member: words for e in ledger.read(wider.bundle)
             if e["decision"] == "launched"
             for member, words in (e.get("walks") or {}).items()}
    for stage in ("device", "transmission"):
        run = _runs_of(wider, stage)[0]
        assert taken_from(run, "v0") == f"P/transport/{shown[stage]}/v0", \
            stage
        assert taken_from(run, "v0.4") is None, stage
        assert read_copied_from(run / "v0") is None
        assert (f"takes over 0 V, 0.2 V from {shown[stage]}"
                in walks.get(stage, "")), walks
    rec = json.loads((wider.bundle / "T.transport.json").read_text())
    assert [p["bias_v"] for p in rec["points"]] == [0.0, 0.2, 0.4]
    assert [bool(p.get("taken_from")) for p in rec["points"]] == [
        True, True, False]


def test_a_voltage_starts_from_the_closest_one_before_it_in_its_frame(
        reused, tmp_path):
    """§ 2a.9 *Both axes*: each walked voltage starts from the closest
    voltage computed before it in its frame (the SIESTA manual: copy the
    TSDE "from the closest, previously, calculated bias") -- and the walk
    runs it only once that point's step succeeded, which the run's index
    records as the point it needs (§ 2a.11).  Voltages of both signs,
    `0, 0.2, 0.4, -0.2, -0.4`, the device's first launch planned cold, so
    every point is walked: -0.2 V needs 0 V, not 0.4 V, the voltage walked
    before it; -0.4 V needs -0.2 V.  API-LEVEL: the plan is the launch
    verb's own (`submit.plan_launch`); the index is read through its
    reader.  THE SILENT FAILURE: the -0.2 V point started from the 0.4 V
    density, and not run when the 0.4 V point failed.  MUTATION THIS MUST
    FAIL AGAINST: a point's start the voltage before it in its frame's
    list (`_before` answering ``earlier[-1]``)."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.naming import stage_home
    from molbuilder.jobset.submit import plan_launch
    from molbuilder import runpoints as rp
    from molbuilder.task import of as task_of
    from molbuilder.transport.stages import Point
    signed = reused["signed"]
    plan = plan_launch(open_calculation(signed.bundle), mode="direct",
                       only="device", cold=True, record=False,
                       told=dict(kind="task", stage="device", trial=None,
                                 mode="direct", flags=["--cold"]))
    names = stage_home(signed.bundle, task_of(signed.bundle),
                       "device").names
    planned = rp.index_path(signed.attempt("device"), names)
    (tmp_path / planned.name).write_text(plan.writes.read_text(planned))
    index = rp.read_index(tmp_path / planned.name)
    needs = {e["facts"]["bias_v"]: e["needs"] for e in index["points"]}
    def at(v):
        return [Point(frame=None, volts=v).rel]
    assert needs == {0.0: [], 0.2: at(0.0), 0.4: at(0.2), -0.2: at(0.0),
                     -0.4: at(-0.2)}, needs


def test_a_fitted_window_computes_only_the_energies_the_finished_point_did_not(
        reused):
    """`engines/transport-reuse.md` § 8, *A transmission point's energies* and *A wider window,
    fitted*: the window asked fitted to the finished grid -- every finished
    energy a point of it, recorded as fitted; each transmission point
    shares the energies the finished point computed and computes the rest,
    as line contours in its deck; its `shared/` holds the finished point's
    files and their record; and the point's result is its grid, joined --
    every energy of it, T(E) at the shared energies the finished point's,
    its current the record's, said so.  THE SILENT FAILURE: a wider window
    computing again every energy the finished point holds, or joining the
    two on another grid -- a curve whose shared energies are not the
    finished point's."""
    import json
    import numpy as np
    from molbuilder.runrecord import read_copied_from
    from molbuilder.transport.energies import grid
    fitted, finished = reused["fitted"], reused["finished"]
    said = fitted.said["describe"].output
    # THE CATALOGUE'S DEFAULT WINDOW, -2.005…2.005 eV at 401 points,
    # fitted to -3…3 eV (the contract's own example) -- the transmission's
    # own values, where the page's *use these* writes them.
    assert ("-3…3 eV asked, fitted to the finished grid -- "
            "-3.00500…3.00500 eV at 601 points") in said, said
    own = next(st["overrides"] for st in json.loads(
        (fitted.bundle / "task.json").read_text())["stages"]
               if st["name"] == "transmission")
    bare = fitted.said["prep bare"].output
    assert bare.count("shares 401 of 601 energies") == 2, bare
    assert bare.count("computes 200 here") == 2, bare
    run = _runs_of(fitted, "transmission")[0]
    for pt in ("v0", "v0.2"):
        assert read_copied_from(run / pt / "shared") == (
            f"P/transport/T/05_transmission/run-0/{pt}")
    window = grid(own["transmission_emin_ev"], own["transmission_emax_ev"],
                  own["transmission_n_points"])
    a = json.loads((finished.bundle / "T.transport.json").read_text())
    b = json.loads((fitted.bundle / "T.transport.json").read_text())
    assert a["points"] and len(b["points"]) == len(a["points"]), (
        len(a["points"]), len(b["points"]))
    for pa, pb in zip(a["points"], b["points"]):
        e = np.asarray(pb["energy_ev"])
        assert e.size == 601 and np.max(np.abs(e - window)) < 1e-9
        at = [int(np.argmin(np.abs(e - x))) for x in pa["energy_ev"]]
        assert np.array_equal(np.asarray(pb["transmission"])[at],
                              pa["transmission"])
        assert pb["current_from"] == "joined"
        assert pb["printed_a"] == {}
        assert pb["shared"]["held"] == 401 and pb["shared"]["computed"] == 200
        if pa["current_a"]:
            assert abs(pb["current_a"] / pa["current_a"] - 1) < 1e-4


@pytest.mark.parametrize("which", ["fitted", "finer"])
def test_a_sharing_points_round_says_the_records_conductance(reused, which):
    """`engines/transport-reuse.md` § 8, *the point's result is its grid, joined*; `run-reports.md`
    § 2.9: a transmission point that shares energies with a finished point
    computes only part of its grid -- a wider window's wings, a finer
    one's energies between the finished ones -- and the round that point
    ends in says its G/G0 as the record does, T(E_F) on the grid joined --
    whole, as the job reads each point (`run_words.point_fact`): the
    message prints four digits, which this junction's T(E), near 1 across
    the window, cannot tell apart.  The silent failure: a conductance
    interpolated across the energies the point did not compute itself."""
    from molbuilder.jobset.naming import stage_home
    from molbuilder.task import of as task_of
    from molbuilder.transport.run_words import point_fact
    c = reused[which]
    assert notified(c, "transmission", 0) == ["start", "milestone", "finish"]
    rec = _record(c)
    index, rows = _run_index(c, "transmission", 0)
    task = task_of(c.bundle)
    names = stage_home(c.bundle, task, "transmission").names
    record_g = {p["bias_v"]: p["conductance_g0"] for p in rec["points"]}
    for r in rows:
        g, why = point_fact(index, r, c.attempt("transmission", 0), names)
        assert g == pytest.approx(record_g[r["bias_v"]], rel=1e-9), (
            r["rel"], g, why, record_g)
    milestone, = told(c, "milestone", "transmission", 0)
    _same_words(milestone.split(" | ")[0],
                f"running ({_round_said(rec, 'transmission', _BIAS[0], 1)})")
    finish, = told(c, "finish", "transmission", 0)
    _same_words(finish.split(" | ")[0],
                f"finished ({_round_said(rec, 'transmission', _BIAS[1], 1)})")


def test_a_finer_grid_keeps_every_finished_energy_and_reads_its_data_file(
        reused):
    """`engines/transport-reuse.md` § 8, *A wider window, fitted* -- three times finer: each point's
    new energies lie between the finished ones, its deck's contours
    interleaved, which TBtrans keeps in its data file contour by contour
    and prints in its text files sorted (`model/parse.md` § 5e, *Both
    ascending*); the point's result is its grid, ascending, T at the
    finished energies the finished point's; its data file read by
    `summarize task`, its digest kept, its regions drawn.  The silent
    failure: every point sharing a finer grid refused as not one grid."""
    import json
    import numpy as np
    from molbuilder.transport.energies import grid
    finer, finished = reused["finer"], reused["finished"]
    own = next(st["overrides"] for st in json.loads(
        (finer.bundle / "task.json").read_text())["stages"]
               if st["name"] == "transmission")
    window = grid(own["transmission_emin_ev"], own["transmission_emax_ev"],
                  own["transmission_n_points"])
    a = json.loads((finished.bundle / "T.transport.json").read_text())
    b = json.loads((finer.bundle / "T.transport.json").read_text())
    assert not b["failed"], b["failed"]
    assert len(b["points"]) == len(a["points"])
    for pa, pb in zip(a["points"], b["points"]):
        e = np.asarray(pb["energy_ev"])
        assert e.size == 3 * len(pa["energy_ev"])
        assert np.max(np.abs(e - window)) < 1e-9 and np.all(np.diff(e) > 0)
        at = [int(np.argmin(np.abs(e - x))) for x in pa["energy_ev"]]
        assert np.array_equal(np.asarray(pb["transmission"])[at],
                              pa["transmission"])
        assert pb["shared"]["held"] == len(pa["energy_ev"])
        assert [d["state"] for d in pb["digest"]] == ["kept", "kept"], (
            pb["digest"])
        # THE REGIONS ON THE SAME ENERGIES AS THE TOTAL: their sum is it.
        regions = np.sum([np.asarray(v) for v in
                          pb["dos"]["by_label"].values()], axis=0)
        assert np.allclose(regions, pb["dos"]["total"],
                           rtol=_PRINTED_AND_SINGLE_RTOL, atol=0)


def test_a_transmission_that_runs_once_shares_as_its_one_point(reused):
    """`engines/transport-reuse.md` § 8, *A transmission point's energies*: under the low-bias
    approximation the transmission runs once -- its one point, the run
    itself -- and, its window fitted wider, shares the energies the
    finished run holds -- here a copy of the finished 0 V point -- its
    `shared/` in its run's folder, its result its grid joined.  THE SILENT
    FAILURE: a transmission that runs once -- no point folder -- computing
    every energy again, or sharing files whose record names no run that
    computed them."""
    from molbuilder.runrecord import read_copied_from
    lowfit = reused["lowfit"]
    bare = lowfit.said["prep bare"].output
    assert ("0 V    shares 401 of 601 energies with "
            "lowbias/05_transmission/run-0 -- computes 200 here") in bare, bare
    # ONE HOP (*A group copied in*): the shared files' `.copied-from` names
    # the result that computed them -- T's 0 V point, of which lowbias holds
    # a copy; the record, the run they are shared from.
    run = _runs_of(lowfit, "transmission")[0]
    assert read_copied_from(run / "shared") == (
        "P/transport/T/05_transmission/run-0/v0")
    (point,) = _record(lowfit)["points"]
    assert point["n_energies"] == 601 and point["current_from"] == "joined"
    assert point["shared"] == {
        "from": "P/transport/lowbias/05_transmission/run-0", "held": 401,
        "computed": 200}


def test_an_extension_keeps_what_its_finished_calculation_computed_once(
        reused):
    """`engines/transport-reuse.md` § 4, *Extending it* (the user, 2026-10-22, 2026-10-23): an
    extension changes what is computed per voltage; the shared values and
    the rungs that run once -- the seed, the leads -- are the finished
    calculation's, drawn at its values and never a control; its voltages
    are the person's to add or remove.  The describe door answers the
    limits; Describe keeps the fixed rungs' own values, refuses a change of
    a fixed one, writing nothing, and answers what will be reused.  Since
    2.65.3 it also refuses, by name and writing nothing, a changed rename
    (*"a changed fixed value, or its rename or its label changed is refused
    by name"*), an empty voltage list (`engines/transport.md` § 2a.10: *"an empty list is written
    by neither"*) and a value the shared panel does not carry (`engines/transport-tab.md` § 3: the
    panel holds *"every value binding all five rungs"*); and what a request
    leaves out is the finished calculation's -- its voltages, their
    treatment, its junction and rename (*Describing it*: *"voltages typed
    with no treatment keep the finished calculation's, as the Transport tab
    does"*; `web/web-api.md`, `/api/transport/describe`: *"an extension's
    `bias`, `junction` or `swap_electrodes` left out keeps the finished
    calculation's"*), as the plan alone answers it.  The silent failure: an
    extension whose seed was edited on the page, its every group run again
    while the person thought they only added a voltage; or one whose
    voltages fell back to the single bias, or whose added voltage ran under
    another treatment, because the page left them out."""
    import json
    attempt, code, answer, page = reused["page"]
    locks, refusals, kept = reused["kept"]
    assert attempt["extend"]["fixed"] == ["seed", "electrode_L",
                                          "electrode_R"], attempt["extend"]
    # ITS VOLTAGES, as the EXTENDING line says them: the one spelling of a
    # voltage, *0 V*, its number as a bias point's folder spells it
    # (`units.volts_words`; `web/web-api.md`, `bias_words`).
    assert attempt["bias"] == list(_BIAS), attempt["bias"]
    assert attempt.get("bias_words") == "0 V, 0.2 V", attempt
    # EVERY CONTROL'S SENTENCE, whole, from the one door.
    assert set(attempt["extend"]["says"]) >= {
        "bias", "treatment", "window", "shared", "fixed", "seed",
        "electrode_L", "electrode_R", "device", "transmission"}, \
        attempt["extend"]["says"]
    # Every shared and seed field drawn, never a control -- the finished
    # calculation's, or its rung's role's -- at the value the run had; the
    # device's and the transmission's offered.
    for name in ("shared", "seed", "electrode_L"):
        got = locks[name]
        assert got["locked"] == got["fields"] and got["ours"], (name, got)
        assert not got["blank"], (name, got["blank"])
    for name in ("device", "transmission"):
        assert locks[name]["ours"] == 0, (name, locks[name])
    # THE WAY OUT CARRIES WHAT A PERSON CHOSE, and nothing else: a rung's
    # own values, and a shared value its template says is the person's --
    # never a default, never a value cited from the junction.
    finished = json.loads((reused["finished"].bundle / "task.json")
                          .read_text())
    own = {s["name"]: s.get("overrides", {}) for s in finished["stages"]}
    for name in ("shared", "seed", "electrode_L"):
        for field, (chosen, blank, source, stated) in (
                locks[name]["chosen"].items()):
            mine = field in own.get(name, {})
            assert chosen == (mine or source == "person"), (name, field,
                                                            source)
            # ...AND A VALUE NOBODY GAVE STAYS BLANK, never cited anew.
            assert blank == (not mine and not stated), (name, field)
    # EACH REFUSED BY NAME, saying whose the value is.
    for step, said in (("a seed value", "seed's values are fixed by T"),
                       ("a shared value", "the shared values are fixed by T"),
                       ("its rename", "the electrodes' rename "
                                      "(swap_electrodes) is fixed by T"),
                       ("no voltage", "bias: state the voltages"),
                       ("a value the shared panel does not carry",
                        "'mixing_weight' is not a shared value")):
        status, error, _where = refusals[step]
        assert status == 400 and said in error, (step, error)
    assert not any(kept.iterdir()), list(kept.iterdir())
    # WHAT A REQUEST LEAVES OUT, the finished calculation's: every group
    # copied in and no voltage left unasked; a voltage more with no
    # treatment walked self-consistently, as T ran, its others taken over.
    status, said = reused["left out"]["everything"]
    assert status == 200 and said["ok"] and said["manifest"], said
    plan = "\n".join(said["manifest"])
    assert _copied_in(plan) == [1, 2, 3] and "not asked here" not in plan, (
        plan)
    status, said = reused["left out"]["the treatment"]
    assert status == 200 and said["ok"] and said["manifest"], said
    plan = "\n".join(said["manifest"])
    for stage in ("device", "transmission"):
        (line,) = [ln for ln in plan.splitlines()
                   if f"{stage}: takes over 0 V, 0.2 V from " in ln]
        assert line.endswith("; walks 0.4 V"), plan
    # The fixed rungs hold the finished calculation's own values.
    made = json.loads((page / "task.json").read_text())
    for st in made["stages"]:
        if st["name"] in ("seed", "electrode_L", "electrode_R"):
            assert st.get("overrides", {}) == own[st["name"]], st
    assert answer["manifest"][0].startswith("reuses P/transport/T"), answer


def test_task_setups_save_of_an_extension_writes_and_prep_says_what_it_means(
        reused):
    """`engines/transport-reuse.md` § 4, *Extending it*: *"The command line limits no value: a fixed
    value typed into the template is the person's, and the manifest names
    what it makes run again"*; `job-system.md`, *Changed after it ran*:
    *"nothing about what has run refuses an edit"*; § 4, the junction a
    structure, its rename part of it: *"once a stage has run, the junction
    it ran on is never replaced"*.  An extension's seed value saved on Task
    setup before its first prep is written, and the plan prepares the
    seed's group here, saying why; its rename flipped once its groups were
    copied in is written, and prep refuses to compose the junction again.
    THE SILENT FAILURES: a seed value saved, and the seed's group still
    copied in from a run of another calculation; a rename saved, and the
    junction the copied runs ran on replaced under them."""
    import json
    c = reused["seed saved"]
    assert c.saved.status_code == 200, c.saved.get_json()
    (seed,) = [st for st in json.loads((c.bundle / "task.json").read_text())
               ["stages"] if st["name"] == "seed"]
    assert seed["overrides"]["mixing_weight"] == 0.31, seed
    bare = c.said["prep bare"].output
    assert 1 not in _copied_in(bare), bare
    (line,) = [ln for ln in bare.splitlines()
               if ln.lstrip().startswith("group 1  ")
               and "would be prepared here -- " in ln]
    assert "seed: " in line and "ran another calculation" in line, line
    c = reused["renamed"]
    assert c.saved.status_code == 200, c.saved.get_json()
    said = c.said["prep"]
    words = " ".join(said.output.split())
    assert said.exit_code != 0, said.output
    assert "this calculation's junction is not composed again" in words \
        and "a launched stage's junction is never replaced" in words, words


def test_a_launched_groups_run_card_change_is_prepared_again_for_its_request(
        junction):
    """`job-system.md`, *The task*, *Changed since prepared*, the launched
    row, and *The next step*; `job-request.md` § 5: a launched group whose
    job request alone changed -- the ranks of the finished junction's
    transmission raised -- keeps its own state, *finished*, and the status
    door says after it what changed since its prep, each difference the run
    card's, *its runs computed it as prepared*; its way on is its prep
    again, its runs kept, never the three lines that start the group from
    the beginning.  The silent failure: a person following the status to
    the restore, throwing the finished runs away for a bigger request."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.prepared_with import RUN_CARD
    from molbuilder.jobset.runstatus import jobset_status
    from support.road import read_request, write_request

    def more_ranks(copy):
        req = read_request(copy.bundle)
        req["execution"]["mpi_np"] = int(req["execution"]["mpi_np"]) + 1
        write_request(copy.bundle, req)

    base = RealRun(tree=junction.tree,
                   bundle=junction.tree / "P" / "transport" / "T")
    made = copy_of(base, "ranks", more_ranks)
    said = stage_status(made.bundle, "transmission").changed
    assert said and all(d.kind == RUN_CARD for d in said), said
    step = next(s for s in jobset_status(open_calculation(made.bundle)).steps
                if "transmission" in s.stages)
    assert step.state == "finished", step
    for w in ("changed since prepared", "run card mpi_np: ",
              "its runs computed it as prepared"):
        assert w in step.words, (w, step.words)
    assert any("prep task --group" in ln for ln in step.lines), step.lines
    assert not any("checkpoint restore" in ln for ln in step.lines), step.lines


def test_a_rung_of_points_changed_after_its_prep_is_said_by_status(reused):
    """`job-system.md`, *The task*, *Changed since prepared*, and *The next
    step*: a rung of points' energy points changed on Task setup after its
    prep, nothing launched -- its group keeps its own state, ready or
    waiting, and the status door says after it the value, was and now, *it
    launches as prepared*, its way on its group's prep; nothing is refused,
    the launch sending what prep wrote.  The silent failure: a
    transmission's prepared decks holding the old energy points with
    nothing saying so."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.runstatus import jobset_status
    bundle = reused["edited"].bundle
    said = stage_status(bundle, "transmission").changed
    assert any(d.said.startswith("transmission_n_points: ")
               and d.said.endswith("→ 7") for d in said), said
    step = next(s for s in jobset_status(open_calculation(bundle)).steps
                if "transmission" in s.stages)
    assert step.state in ("ready", "waiting"), step
    for w in ("changed since prepared", "transmission_n_points: ",
              "it launches as prepared"):
        assert w in step.words, (w, step.words)
    assert any(ln.startswith(f"{TYPED} jobset prep task --group")
               for ln in step.lines), step


def test_the_transport_tab_describes_a_calculation_that_reuses_one(reused):
    """`engines/transport-reuse.md` § 11, *On the page*, and § 3, *Describing it*: the junction card's
    picker takes a transport calculation's folder -- the describe door
    answers its meta line, its junction's citation and `reuses` -- and
    Describe writes what `molbuilder describe --reuses` writes: its three
    statement files, its description with `reuses` and its template as the
    panel left it -- the junction and the pseudopotentials are its first
    prep's (2.65.4).  THE SILENT FAILURE: a describe that copies the
    finished junction and pseudopotentials ahead of any prep, which no prep
    checks against the finished calculation as it then reads."""
    import json
    attempt, code, answer, page = reused["page"]
    assert attempt["reuses"] == "P/transport/T"
    assert attempt["summary"].startswith("a transport calculation · T · ")
    # ITS VOLTAGES IN THE ONE SPELLING every surface says a voltage in
    # (`units.volts_words`; the user, 2026-11-22) -- as the bias control on
    # the same page says them.
    assert " · 0 V, 0.2 V · " in attempt["summary"], attempt["summary"]
    assert code == 200 and answer["ok"], answer
    task = json.loads((page / "task.json").read_text())
    assert task["reuses"] == "P/transport/T"
    # ...THE COLUMNS THE FINISHED CALCULATION VARIES kept, as the command
    # line keeps them (`engines/stages.md` § 6.2: `varies` is the person's
    # intent) -- T's own mixing weights, promoted on Task setup.  MUTATION
    # THIS MUST FAIL AGAINST: the reuse branch writing the page's own
    # columns alone (`fresh_varies`).
    finished = json.loads((reused["finished"].bundle / "task.json")
                          .read_text())
    assert "mixing_weight" in finished["varies"], finished["varies"]
    assert set(finished["varies"]) <= set(task["varies"]), task["varies"]
    # NOTHING CHANGED ON THE PANEL, nothing changed in the template: each
    # value and whose it is, as the finished calculation's.
    assert ((page / "T.template.toml").read_text()
            == (reused["finished"].bundle / "T.template.toml").read_text())
    assert sorted(answer["written"]) == sorted([
        "T.template.toml", "task.json", "job-request.json"]), answer
    for f in ("junction.xyz", "slot-provenance.json", "H.psml",
              "pseudos/H.psml"):
        assert not (page / f).exists(), f


def test_the_tab_cites_a_frame_set_of_the_junction_it_extends(
        reused, page, monkeypatch):
    """`engines/transport-reuse.md` § 5, *A frame set of the same junction*, and § 11, *On the page*, on the
    Transport tab (`web/tabs.md` § 4), driven by its clicks: extending O,
    the page says EXTENDING O, draws neither the shared panel, the
    chemistry card nor the seed's and the leads' tabs, folds what O fixes
    into a view-only list, and shows the plan before anything is written;
    the junction choice names O's junction, one frame; *Choose a frame
    set…* opens the picker, whose line for the mode's set says its frame 0
    is the junction O ran, and citing it moves the readout, the junction
    line and the plan to the set; a set whose frame 0 is another junction
    is refused where it is picked, the set held staying held; a reload
    keeps the set; choosing O's junction goes back; and the set cited
    again, Describe writes it as the junction of a calculation reusing O,
    its label O's.

    MUTATIONS THIS MUST FAIL AGAINST: the page sending O's junction while
    showing the set; the reload dropping the set; the picker asking without
    `reuses`, so the moved set cites; a plan not asked again when the
    junction changes."""
    from conftest import point_the_one_door_at
    from molbuilder.task import of as task_of
    from support.live_server import serve
    from support.sidebar import committed, walk_to
    junction, once = reused["finished"], reused["once"]
    tree = junction.tree.resolve()
    point_the_one_door_at(tree.parent, monkeypatch.setenv)
    dest = tree / "P" / "transport" / "tabframed"
    dest.mkdir()
    readout = page.locator("#transport-junction-readout")
    status = page.locator("#transport-status")

    def line():
        return page.locator("#transport-extend-junction").inner_text()

    def pick(rel):
        """*Choose a frame set…*, the tree walked to ``rel``
        (:func:`_picked_in_the_tree`), cited: the picked one's line."""
        said = _picked_in_the_tree(page, "#transport-extend-frameset-btn",
                                   tree, rel)
        page.locator("dialog.molbuilder-tree-picker-dialog").get_by_role(
            "button", name="Cite this").click()
        return said

    plan = page.locator("#transport-send-manifest")
    with serve() as base:
        _cited_on_the_tab(page, base, junction, cite="P/transport/O")
        # THE SIDEBAR ON THE NEW FOLDER, walked to by its rows -- where
        # Describe writes, and where the tab comes back to on a reload
        # (`web/projects.md` § 2).
        walk_to(page, dest)
        assert "the one O ran, one frame" in line(), line()
        # AN EXTENSION'S OWN LAYOUT: what you are doing; O's fixed values
        # not drawn as controls, but listed, folded; the plan before
        # Describe -- O's own junction, every group copied in.
        expect(page.locator("#transport-mode")).to_contain_text(
            "EXTENDING O")
        # ...ITS FIVE PARTS, in order, the way out in the first.
        for card, part in (("#junction-card", "1. What you are doing"),
                           ("#parameters-card", "3. What you can change"),
                           ("#transport-fixed-card", "4. Fixed by O"),
                           ("#composite-card", "5. The plan, then Describe")):
            expect(page.locator(f"{card} > h2")).to_have_text(part)
        expect(page.locator("#transport-extend-out "
                            "#transport-extend-leave-btn")).to_be_visible()
        for card in ("#shared-card", "#chemistry-card"):
            expect(page.locator(card)).to_be_hidden()
        for rung in ("seed", "electrode_L", "electrode_R"):
            expect(page.locator(f'.tab-btn[data-tab="{rung}"]')).to_be_hidden()
        expect(page.locator('.tab-btn[data-tab="device"]')).to_be_visible()
        page.locator("#transport-extend-fixed > summary").click()
        expect(page.locator("#transport-extend-fixed-list")).to_contain_text(
            "Shared by every stage")
        expect(plan).to_contain_text("group 2  device", timeout=120000)
        assert _copied_in(plan.inner_text()) == [1, 2, 3], plan.inner_text()
        # A CHANGE ASKS THE PLAN AGAIN: the device's mixing weight typed --
        # the device then computed here, its difference named -- and a
        # reload brings the value back, said, with the way back to O's own.
        page.locator('.tab-btn[data-tab="device"]').click()
        committed(page, page.locator("#t-device-mixing-weight"), "0.07")
        expect(plan).to_contain_text("ran another calculation",
                                     timeout=120000)
        page.reload(wait_until="domcontentloaded")
        notice = page.locator("#transport-extend-restored")
        expect(notice).to_contain_text(
            "Restored values you typed for O before", timeout=60000)
        # THE VALUE TYPED, and no field left blank (a blank is no value).
        assert "0.07" in notice.inner_text(), notice.inner_text()
        assert "null" not in notice.inner_text(), notice.inner_text()
        page.locator("#transport-extend-own-values-btn").click()
        expect(notice).to_be_hidden()
        # THE PLAN ASKED AGAIN for O's own values -- its answer waited for,
        # never read off a box a reload left empty.
        expect(plan).to_contain_text("group 3  transmission", timeout=120000)
        expect(plan).not_to_contain_text("ran another calculation",
                                         timeout=120000)
        assert _copied_in(plan.inner_text()) == [1, 2, 3], plan.inner_text()
        said = pick(junction.frame_set)
        assert "its first frame is the junction O ran" in said, said
        expect(readout).to_have_text(junction.frame_set, timeout=30000)
        assert "a frame set whose first frame is the junction O ran" in line(), \
            line()
        # ...THE PLAN FOLLOWS THE SET: frame 0's results taken over.
        expect(plan).to_contain_text("takes over frame 1",
                                     timeout=120000)
        # ANOTHER JUNCTION, refused where it is picked.
        said = pick("P/structure/moved.xyz")
        assert "its first frame is not the junction O ran" in said, said
        expect(status).to_contain_text("its first frame is not the junction O "
                                       "ran", timeout=30000)
        expect(readout).to_have_text(junction.frame_set)
        # A RELOAD KEEPS THE SET -- and O's own values put back stay put:
        # nothing restored to say.
        page.reload(wait_until="domcontentloaded")
        expect(readout).to_have_text(junction.frame_set, timeout=60000)
        expect(plan).to_contain_text("group 3  transmission", timeout=120000)
        expect(notice).to_be_hidden()
        assert "a frame set whose first frame is the junction O ran" in line(), \
            line()
        # BACK TO O'S JUNCTION, and the set cited again.
        page.locator("#transport-extend-own-btn").click()
        expect(readout).to_have_text(junction.cite)
        assert "the one O ran, one frame" in line(), line()
        pick(junction.frame_set)
        expect(readout).to_have_text(junction.frame_set, timeout=30000)
        send = page.locator("#transport-send-btn")
        expect(send).to_be_enabled(timeout=60000)
        with page.expect_response(
                lambda r: r.url.endswith("/api/transport/describe"),
                timeout=120000) as described:
            send.click()
        answer = described.value.json()
        assert answer.get("ok"), answer
    task = task_of(dest)
    assert task.slots["junction"] == junction.frame_set
    assert task.reuses == "P/transport/O"
    assert task.label == task_of(once.bundle).label


def _junction_edited(copy):
    """A person's hand edit of the composed junction: its first atom moved
    0.1 Angstrom along x in the xyz, the sidecar left as prep wrote it, so
    its geometry is no longer the one the sidecar pins."""
    from molbuilder.runfiles import JUNCTION_FILE
    xyz = copy.bundle / JUNCTION_FILE
    lines = xyz.read_text().splitlines()
    element, x, *rest = lines[2].split()
    lines[2] = " ".join([element, f"{float(x) + 0.1:.8f}", *rest])
    xyz.write_text("\n".join(lines) + "\n")


def test_a_junction_that_does_not_read_is_said_and_the_points_still_read(
        junction, monkeypatch):
    """`engines/transport-results.md` § 11, *A record that does not read is said, never the whole report
    refused*: the composed junction edited by hand so it no longer reads --
    the report says why where it draws the junction, and every point still
    reads; a selection's PDOS and the data file, which name its atoms,
    refuse in the junction's reader's words, so `summarize task` says it
    and never traces back.  The silent failure (F12's review, E-D1): an
    HTML 500 on the Results tab, a Python traceback from `summarize`."""
    from conftest import point_the_one_door_at
    from support.road import jobset
    from molbuilder.calculation import open as open_calculation
    from molbuilder.transport.record import collect_record
    from support.road import served
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    run = copy_of(junction.unread, "junction-edited", _junction_edited)
    rec = collect_record(open_calculation(run.bundle), partial=True)
    assert "the composed junction, junction.xyz, does not read" in (
        rec["junction_unread"] or ""), rec["junction_unread"]
    assert rec["junction_file"] is None
    assert len(rec["points"]) == len(_BIAS), rec["failed"]
    client = served()
    page = client.get(f"/api/transport/record?path={run.bundle}")
    assert page.status_code == 200 and (
        page.get_json()["record"]["junction_unread"]), (
        page.status_code, page.get_data(as_text=True)[:300])
    got = client.get(f"/api/transport/pdos?path={run.bundle}"
                     f"&atoms=0&point={_BIAS[0]}&orbitals=all")
    assert got.status_code == 400 and "does not read" in (
        got.get_json()["error"]), (got.status_code, got.get_data(as_text=True)[:300])
    r = jobset("summarize", "task", "--bundle", run.bundle)
    assert r.exit_code != 0 and "does not read" in r.output, r.output
    assert isinstance(r.exception, SystemExit), repr(r.exception)
    # ...AND A LAUNCH OF ITS POINTS -- cold, every point run again --
    # refuses in words, sending nothing.
    r = jobset("launch", "task", "--stage", "transmission", "--mode",
               "direct", "--foreground", "--yes", "--cold", "--bundle",
               run.bundle)
    assert r.exit_code != 0 and "does not read" in r.output, r.output
    assert isinstance(r.exception, SystemExit), repr(r.exception)


def test_the_report_says_why_its_junction_does_not_read(junction, page,
                                                        monkeypatch):
    """`web/results.md` § 2.5; `engines/transport-results.md` § 11: the report of a calculation whose
    composed junction no longer reads (the hand edit above) draws its curves
    and says, where the junction would be drawn, why it does not read.
    Opened as a person opens it: the Results tab on the calculation's
    folder, its report chosen in the menu.  The silent failure: the page
    saying the junction is composed at prep -- which it was."""
    from conftest import point_the_one_door_at
    from support.live_server import serve
    from support.sidebar import result_picked, results_on
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    run = copy_of(junction.unread, "junction-edited", _junction_edited)
    task = (run.bundle / "task.json").resolve()
    with serve() as base:
        results_on(page, base, run.bundle)
        result_picked(page, str(task))
        page.locator("#inspector-host .transport-curves-card").wait_for(
            timeout=60000)
        said = page.locator("#inspector-host .transport-note").all_inner_texts()
        assert any("junction.xyz, does not read" in s for s in said), said


#: A POINT'S RECORD OF WHAT IT SHARES, broken by hand: ``(name, the edit
#: of its one ``"held":`` entry, what its reader says)`` -- JSON that does
#: not parse, and JSON that parses without the entry.
_SHARED_BROKEN = [
    ("does-not-parse", '"held"', "holds JSON that does not parse"),
    ("entry-missing", '"kept":', "lacks its 'held' entry"),
]


@pytest.mark.parametrize("name, edited, said", _SHARED_BROKEN,
                         ids=[b[0] for b in _SHARED_BROKEN])
def test_a_point_whose_shared_record_does_not_read_is_said_on_it_alone(
        junction, reused, monkeypatch, name, edited, said):
    """`engines/transport-results.md` § 11, *A record that does not read is said, never the whole report
    refused*: one transmission point of the fitted window, which shares
    energies with the finished calculation, has the record of what it
    shares broken in its deck -- that point is not done, in its reader's
    words, on its own, and the others still read; `status` and `summarize
    task` say it and never trace back.  The silent failure (F12's review,
    E-D2): the whole report refused, a traceback from `status` and
    `summarize`."""
    from conftest import point_the_one_door_at
    from support.road import jobset
    from molbuilder.calculation import open as open_calculation
    from molbuilder.runs import run_of
    from molbuilder.transport.energies import sharing_of
    from molbuilder.transport.record import collect_record
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)

    def one_shared_record_broken(copy):
        from molbuilder.transport.stages import Point
        for v in _BIAS:
            folder = copy.attempt("transmission") / Point(volts=v).rel
            if sharing_of(folder) is not None:
                deck = run_of(folder).deck
                text = deck.read_text()
                assert text.count('"held":') == 1, deck
                deck.write_text(text.replace('"held":', edited))
                return
        raise AssertionError("no point of the fitted window shares energies")
    run = copy_of(reused["fitted"], f"shared-record-{name}",
                  one_shared_record_broken)
    rec = collect_record(open_calculation(run.bundle), partial=True)
    unread = [f for f in rec["failed"] if said in f["why"]]
    assert len(unread) == 1 and unread[0]["state"] == "finished", (
        rec["failed"])
    assert rec["points"], "the other points no longer read"
    for words in (("status", "transmission"), ("summarize", "task")):
        r = jobset(*words, "--bundle", run.bundle)
        assert r.exception is None or isinstance(r.exception, SystemExit), (
            words, repr(r.exception), r.output)


#: THE EXAMPLE NOTEBOOK RUN AS A PERSON RUNS IT, on `molbuilder-jupyternb`'s
#: own Python: ``B`` set to a calculation's folder in its Part III cell -- the
#: one line a person changes -- every cell run, and the notebook so run
#: written for the test to read.
_NOTEBOOK_RUNNER = """
import sys
import nbformat
from nbclient import NotebookClient
nb = nbformat.read(sys.argv[1], as_version=4)
cell = next(c for c in nb.cells if c.cell_type == "code"
            and "\\nB = None\\n" in c.source)
cell.source = cell.source.replace("\\nB = None\\n",
                                  f"\\nB = Path({sys.argv[3]!r})\\n")
for c in nb.cells:
    if c.cell_type == "code":
        c.outputs, c.execution_count = [], None
NotebookClient(nb, kernel_name="python3", timeout=900, record_timing=False,
               resources={"metadata": {"path": sys.argv[4]}}).execute()
nbformat.write(nb, sys.argv[2])
"""


def _the_notebook_on(calculation: Path, tree: Path, tmp_path: Path) -> list:
    """The shipped transport notebook run whole with ``B`` the
    ``calculation`` -- in the projects tree ``tree`` -- and, of its Part III
    (the cells after its ``## Part III`` heading), each code cell's printed
    lines and whether it drew."""
    from support.real_engine import env_bin
    from molbuilder import data_dir
    from molbuilder.jupyter import notebook_environment
    notebook = data_dir() / "examples" / "transport-junction-by-hand.ipynb"
    base = {k: v for k, v in os.environ.items()
            if not k.startswith("MOLBUILDER_")}
    base.update(MOLBUILDER_PROJECTS=str(tree),
                MOLBUILDER_CONFIG_DIR=str(tmp_path / "cfg"),
                TMPDIR=str(tmp_path), MPLCONFIGDIR=str(tmp_path / "mpl"),
                IPYTHONDIR=str(tmp_path / "ipython"),
                JUPYTER_RUNTIME_DIR=str(tmp_path / "jupyter-runtime"),
                JUPYTER_DATA_DIR=str(tmp_path / "jupyter-data"))
    ran = tmp_path / "ran.ipynb"
    done = subprocess.run(
        [str(env_bin("molbuilder-jupyternb") / "python"), "-c",
         _NOTEBOOK_RUNNER, str(notebook), str(ran), str(calculation),
         str(tmp_path)],
        env=notebook_environment("", base=base), capture_output=True,
        text=True, timeout=1800)
    assert done.returncode == 0, (done.stdout + done.stderr)[-6000:]
    cells = json.loads(ran.read_text())["cells"]
    start = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown"
                 and "".join(c["source"]).startswith("## Part III"))
    return [("".join("".join(o.get("text", "")) for o in c["outputs"]
                     if o["output_type"] == "stream").splitlines(),
             any("image/png" in o.get("data", {}) for o in c["outputs"]))
            for c in cells[start:] if c["cell_type"] == "code"]


def _device_points(base: Path) -> list:
    """The device's points as its runs list them (§ 2a.11; the run door's
    `points_listed`, each run's own index): each attempt's points -- its
    voltages, a frame set's frames and their voltages -- or an attempt itself
    where it has no point level."""
    from molbuilder.runs import points_listed
    points = []
    for attempt in sorted((base / "04_device").glob("run-*")):
        listed = points_listed(attempt)
        points += [attempt / rel for rel in listed] if listed else [attempt]
    return sorted(p.relative_to(base).as_posix() for p in points)


def _comparisons(lines) -> set:
    """Each bias comparison the device cell printed, ``(first, last)``."""
    said = {re.fullmatch(r"Diagonal bias shift, H\((.+)\) − H\((.+)\) "
                         r"\(eV\):", line) for line in lines}
    return {(m[2], m[1]) for m in said if m}


@needs("molbuilder-jupyternb")
@pytest.mark.parametrize("which", ["sweep", "frames", "one voltage",
                                   "a frame set at one voltage",
                                   "a point's shared energies"])
def test_the_example_notebook_reads_the_calculation_a_person_names(
        junction, reused, which, tmp_path):
    """`engines/transport-physics.md` § 2.11, the notebook: its Part III, ``B`` set
    to a transport calculation, reads every point the calculation holds --
    each attempt's voltages, its frames, each frame's voltages, or the run
    itself where it has no point -- its lead's blocks, its runs' provenance notes, each
    device point's Mulliken populations, the bias in the Hamiltonian between
    two voltages of one frame of one attempt alone, and the results through
    the data file's door: each point's transmission, G and current, the I-V
    and the bias treatment -- and writes nothing into the calculation.  The
    hydrogen chain is one perfect channel: G = G0, 22 electrons on the
    device less its small dQ.

    THE SILENT FAILURES: a point left unread, or a second attempt read as
    more voltages of the first -- its Hamiltonian's difference printed as
    the bias; two frames' Hamiltonians differenced as a voltage's; a
    provenance note not shown; a calculation with no data file yet stopping
    the cell rather than saying how to make one."""
    run = {"sweep": junction, "frames": junction.from_pair,
           "one voltage": junction.single,
           # THE TWO LAYOUTS A REUSE MAKES (`engines/transport-reuse.md`): a frame set cited at
           # one voltage, and a point whose energies lie in its `shared/`.
           "a frame set at one voltage": reused["framed"],
           "a point's shared energies": reused["fitted"]}[which]
    base = run.bundle
    before = all_written(base)
    (lead, notes, device, results) = _the_notebook_on(base, junction.tree,
                                                      tmp_path)
    assert all_written(base) == before, "the notebook wrote into the calculation"
    label = json.loads((base / "task.json").read_text())["run"]["name"]

    # STEP 1 -- the lead, and the device's points, every one.
    assert any(line.startswith("left electrode 02_electrode_L/run-0 : 9 "
                               "atoms, 9 orbitals") for line in lead[0]), lead
    said_points = next(line for line in lead[0]
                       if line.startswith("the device's points: "))
    assert sorted(ast.literal_eval(
        said_points[len("the device's points: "):])) == _device_points(base)

    # STEP 2 -- every provenance note of the device's and the transmission's
    # runs and points.
    on_disk = sorted(p.relative_to(base).as_posix() for stage in
                     ("04_device", "05_transmission")
                     for p in (base / stage).rglob(".*-from")
                     if p.name in (".gathered-from", ".continued-from")
                     and "shared" not in p.relative_to(base).parts)
    assert sorted(line.split(" → ")[0] for line in notes[0]
                  if " → " in line) == on_disk

    # STEP 3 -- each point's populations, and one bias comparison for each
    # frame of each attempt, never across.
    points = _device_points(base)
    totals = [float(line.split("electrons in all")[0].rsplit(",", 1)[1])
              for line in device[0] if "electrons in all" in line]
    assert len(totals) == len(points), device
    assert all(abs(q - 22) < 0.05 for q in totals), totals
    voltages = {}
    for p in points:
        if Path(p).name.startswith("v"):
            voltages.setdefault(str(Path(p).parent.relative_to("04_device")),
                                []).append(Path(p).relative_to(
                                    "04_device").as_posix())
    expected = set()
    for vs in voltages.values():
        if len(vs) > 1:
            ordered = sorted(vs, key=lambda n: float(Path(n).name[1:]))
            expected.add((ordered[0], ordered[-1]))
    assert _comparisons(device[0]) == expected, device

    # STEP 4 -- the results, from the data file: the treatment the
    # description states, one line a point of the calculation.
    if which == "one voltage":
        assert results[0] == [f"No {label}.transport.nc yet: `molbuilder "
                              "jobset summarize task` writes it once the "
                              "transmission has run."], results
        return
    from molbuilder.runs import points_listed
    from molbuilder.task import of as task_of
    task = task_of(base)
    assert results[0][0] == f"bias treatment: {task.treatment}", results
    # ONE LINE A POINT OF THE CALCULATION -- each frame and voltage once,
    # whichever attempt computed it.
    n_points = len({rel for attempt in (base / "04_device").glob("run-*")
                    for rel in (points_listed(attempt) or ["."])})
    lines = [line for line in results[0] if " G0, I = " in line]
    assert len(lines) == n_points, results
    assert results[1], "the transmission was not drawn"
    if which == "sweep":
        g = [float(line.split("G = ")[1].split(" G0")[0]) for line in lines]
        assert all(abs(x - 1) < 1e-3 for x in g), g
    if len(task.bias) > 1:
        assert results[0][-1 - n_points] == "I–V, computed by tbtrans:"


def test_extending_what_an_older_molbuilder_finished_names_no_scratch_folder(
        junction, monkeypatch):
    """`job-contracts.md` § 6.1b, `engines/transport-reuse.md` § 3 (the user's
    browser walk, 2026-12-16: extending `lowbias`, which an older molbuilder
    finished, the Transport tab said a notice naming
    `.molbuilder-plan-…/lowbias/lowbias.template.toml` beside the same notice
    of the person's template): the plan of an extension, as the tab asks it
    -- the plan alone, written into a hidden scratch folder and read once --
    says the notes of the person's files, never of its copy
    (`persist.unsaid`).  The finished calculation is a copy of the
    junction's, its template stamped as 2.100.0 stamped it; the notes are
    the answer's, as the page shows them (`X-Molbuilder-Said`).  THE SILENT
    FAILURE: a notice naming a folder the person never sees, repeating one
    about their file."""
    from conftest import point_the_one_door_at
    from support.road import served
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)

    def older(copy):
        template = next(copy.bundle.glob("*.template.toml"))
        template.write_text(re.sub(
            r'^schema\s*=\s*".*"$', 'schema = "molbuilder/template@2"',
            template.read_text(), count=1, flags=re.M))
    copy = copy_of(junction, "older-template", older)
    template = next(copy.bundle.glob("*.template.toml"))
    r = served().post("/api/transport/describe", json={
        "engine": "siesta", "plan": True,
        "reuses": str(copy.bundle.relative_to(junction.tree))})
    assert r.status_code == 200, r.get_json()
    said = json.loads(r.headers.get("X-Molbuilder-Said") or "[]")
    assert [n for n in said if template.name in n and "template@2" in n], said
    assert not [n for n in said if ".molbuilder-plan-" in n], said


def test_the_report_is_handed_its_junction_by_its_whole_path(junction,
                                                             monkeypatch):
    """`web/results.md` § 0.3: the page shows what it is sent and composes
    no path.  The Results tab's record answer names the composed junction
    the report draws by its whole path, beside the record
    (`/api/transport/record`, ``junction_path``), so the report opens it as
    sent.  THE SILENT FAILURE (the F12 review, J2-U1): the page joining the
    report's folder and the record's bare file name itself -- the one path
    the page composed."""
    from conftest import point_the_one_door_at
    from support.road import served
    from molbuilder.runfiles import JUNCTION_FILE
    point_the_one_door_at(junction.tree.parent, monkeypatch.setenv)
    got = served().get("/api/transport/record?path="
                       f"{junction.from_pair.bundle}").get_json()
    path = got.get("junction_path")
    assert path is not None and Path(path).is_absolute(), sorted(got)
    assert Path(path).resolve() == (
        junction.from_pair.bundle / JUNCTION_FILE).resolve(), path
    assert Path(path).is_file(), path
