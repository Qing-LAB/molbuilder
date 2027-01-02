"""A VIBRATION'S FRAME SETS, ON THE HOST -- a folder of a vibration calculation
read as the run it names and as that run's vibration, the one writer and
reader of a frame set, the rows it is written in and what each means, and the
weights a set's rows give for a state (`engines/vibration-frames.md` § 1,
§ 4, § 5, § 5.1, § 6, § 7).

MODULE  vibration_frames (L2, the host's; no floor of `execution/
        architecture.md` § 2.1 -- its callers are the surfaces, `postprocess`
        and the export (floor 6), and its imports point down alone: the
        mechanics (`vibration`; the generic tools `oscillator`,
        `oscillator_state`, `distribution`; the result's own
        `spectra.derived`, `spectra.normal_modes`), the structure, its pair
        and its codec (`structure`, `workingcopy_structure`,
        `sidecars.molstruct`), `frameset`, the
        units table and how a refusal quotes a value (`units`), the
        result's reader (`sidecars.spectra`) and
        its files' roles (`runfiles`), the one refusal of an unknown key
        (`persist`), and for the run a folder names the run door (`runs`,
        floor 2), the layout's doors (`identity`, `jobset.naming`,
        `jobset.materialize`, `jobset.ledger`'s spelling of
        a folder, `jobset.errors`), the one door for a run's state
        (`jobset.continuation`, `calculation`, `parse.dirs.job`), where a
        folder lies and the run a file belongs to, read once with how it
        is doing (`calcdirs`, `jobset.runstatus.run_reading`,
        `jobset.runstatus.run_answer`), the
        kinds' words (`kind_table`), the displacement sweep's one rule
        (`spectra.displacement_sweep`), the projects tree (`projects`) and
        the SIESTA calls' names (`siesta.vibration_phases`) -- never
        transport)
ROLE    the result a path names and which run was read
        (:func:`result_file_of` -> :class:`NamedResult`, § 1: a folder of a
        vibration calculation read as the run it names, a result file in
        its run, one in no run refused (:func:`result_in_its_run`) -- the
        one rule the vibration doors, the export and the Spectra page's
        load ask), each read after it holding
        the which-run sentence first in what it refuses
        (:meth:`NamedResult.refusals_name_the_run`), a displacement sweep's
        folder refused (:class:`SeveralResultsRefused`), and the sentence of
        a run that holds no result (:func:`no_result_words`); a vibration
        from either of its forms (:func:`vibration_of`) and a folder read
        as its run's vibration (:func:`vibration_of_run`, § 1);
        the one frame-set writer and its reader (:func:`write_frame_set`,
        :func:`read_frame_set`, § 5) and a mode's outermost move by its
        number (:func:`outermost_move_of`, § 4); the doors' set -- the command line's
        and the page's -- a mode's own in any state asked every time, and
        what a state means for a mode before its set is written
        (:func:`doors_chain`, :func:`frameset_from_mode` -- a folder, the
        command line's -- :func:`frameset_from_result` -- the result a page
        shows, in its run -- :func:`readout`,
        § 6); the rows' vocabulary (:data:`ROWS`, § 5.1: each name, where
        it lives, its kind, unit and meaning, written as the row's note)
        and what a mode's own set assumes (:func:`assumptions_of_a_mode`);
        the weights of a set's rows for a
        state (:func:`weights_for_set`, § 7) -- every state
        a chain or a distribution bound to a mode (`vibration.Mode.bind`)
USED-BY the command line (`molbuilder frameset from-mode`:
        :func:`frameset_from_mode`), the web layer (the spectrum tab's
        load door, its readout, and its write door: :func:`readout`,
        :func:`frameset_from_result`), the post-processing
        layer (`postprocess.vibration`, `write_frame_set`,
        `read_frame_set`, `outermost_move`, `weights_for_set`,
        `reaveraged`, and `raman_view` and `infrared_view` the result a
        path names), the Spectra page's load (a result file in its run:
        :func:`result_in_its_run`), the export (`spectra.export`: the result a path
        names, its reads held by the which-run sentence, a sweep's folder
        refused in its own way on), the vibration pairs' ``no_result``
        parts (`spectra.ladder_line`: a run that holds no result,
        :func:`no_result_words`, :func:`pyscf_no_result_words`) -- which
        the displacement sweep's record, the ladder's row and the stage's
        folder ask -- and the tool that carries the
        example runs (`tools/make_example_runs.py`: the run a
        calculation's folder names)

**The vocabulary is the maker's, never the calculation's** (the user,
2026-10-18: "how to interpret and present the data is entirely result tab or
some other's work"): a transport calculation over the frames reads each
frame's ``weight`` and carries every other row as written
(`model/structure.md` § 2.2f), and its pages show each row by its stored
name, value and unit, interpreting none (`engines/transport-tab.md` § 2); what
a row means is the set's own, its ``note``.  Nothing here refuses a row it
reads; the writer refuses by name what it is asked to write against § 5.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .frameset import FEWEST_FRAMES, TWO_FRAMES_OR_MORE, WEIGHT_ROW
from .runfiles import ROLE_SPECTRA
from .sidecars.spectra import RESULT_FORMS
from .units import finite_number, given_words, whole_number
from .vibration import DEFAULT_NODES, OFFERED_NODES

#: Each atom's mass, the value channel a vibration's set weights its
#: coordinates by (`model/structure-annotations.md`).
MASS_CHANNEL = "mass_amu"

@dataclass(frozen=True)
class Row:
    """One row of the vocabulary (§ 5.1): its ``name`` -- which carries its
    unit where it has one (``unit``, read from the name) -- ``where`` it
    lives (``structure`` or ``frame``), its ``kind`` (``given``,
    ``measured`` from the coordinates, ``derived`` from the others), and
    what it means, ``means``: the words the toolkit writes as the row's
    ``note`` -- the set's own information, which no other module
    interprets (`engines/transport-tab.md` § 2)."""
    name: str
    where: str
    kind: str
    means: str

    @property
    def unit(self) -> Optional[str]:
        """Its unit, the one its name carries (`units.unit_of_name`), or
        ``None`` for a number of none or a text."""
        from .units import unit_of_name
        return unit_of_name(self.name)

    @property
    def unit_written(self) -> Optional[str]:
        """What its maker writes in the row's ``unit``: blank where the name
        carries the unit, ``1`` for a number of none
        (`model/structure.md` § 2.2d) -- a text's ``1`` not kept."""
        return None if self.unit else "1"


#: THE VOCABULARY -- `engines/vibration-frames.md` § 5.1's table, in its
#: order: the rows a vibration's frame set is written in and what each
#: means.
ROWS: Tuple[Row, ...] = (
    Row("vibration_run", "structure", "given",
        "the vibration run the modes were read from -- its folder in the "
        "projects tree"),
    Row("vibration_result_sha256", "structure", "given",
        "the sha256 of that run's result JSON"),
    Row("mass_source", "structure", "given",
        "which masses the mass_amu channel holds, by name, and so which "
        "masses the coordinate Q is measured with: standard atomic weights, "
        "a molbuilder vibration's -- the isotope-averaged standard atomic "
        "weights (chemistry.atomic_mass) the vibration's deck stated, as its "
        "result states them -- and, for a vibration at other masses "
        "(with_masses), each atom whose mass is not the result's and its "
        "mass; every mode "
        "vector L is normalised with the masses the channel holds, "
        "sum_A m_A |L_A|^2 = 1"),
    Row("frequency_scale", "structure", "given",
        "the factor every mode's frequency was scaled by, each pattern kept"),
    Row("assumptions", "structure", "given",
        "the maker's assumptions, in words -- what the weights' average "
        "holds under (science/vibrational-averaging.md § 7, a vibration's "
        "frame set's own)"),
    Row("sampling_rule", "structure", "given",
        "the recipe, by name, that placed the frames and gave their weights: "
        "gauss-hermite, a bell curve's Gauss rule -- a thermal or classical "
        "state's, or a bell curve the person gave -- the frames at the nodes "
        "of an m-point Gauss-Hermite rule for the Gaussian of spread sigma "
        "in Q, so sum_f weight_f X_f is exact for a response X polynomial in "
        "Q of degree below 2m; gauss, any other distribution's own Gauss "
        "rule (n quanta, a photon on a warm mode, a list), its state in "
        "info.state; "
        "monte-carlo, snapshots of every included mode drawn from its "
        "state, each of weight 1/N"),
    Row("sampling_nodes", "structure", "given",
        "a mode's own set: m, the rule's number of nodes, one frame at each "
        "(3: a thermal set's Q = 0, +-sqrt(3) sigma, weighted 2/3, 1/6, "
        "1/6)"),
    Row("samples", "structure", "given",
        "a snapshot set: N, the snapshots drawn -- the frames after frame 0"),
    Row("seed", "structure", "given",
        "a snapshot set: the seed, a whole number 0 or more, each mode's "
        "stream is keyed by (with the mode's number)"),
    Row("start", "structure", "given",
        "a snapshot set: the first snapshot of the seed's sequence drawn -- "
        "0, or where a set continues another"),
    Row("rng", "structure", "given",
        "a snapshot set: the generator and numpy's version -- the same seed "
        "gives the same frames on the same numpy"),
    Row("antithetic", "structure", "given",
        "a snapshot set: 1 when each snapshot is followed by its mirror "
        "(frames 2j-1 and 2j a pair), 0 when every snapshot is drawn alone"),
    Row("modes", "structure", "given",
        "a snapshot set: the modes included, by number"),
    Row("set_apart_modes", "structure", "given",
        "a snapshot set: each mode given a state of its own, in words -- its "
        "state, and its frequency where it is not the unscaled one -- the "
        "result's, or the harmonic one at the set's masses"),
    Row("quantum", "structure", "given",
        "1 when the set's state is quantum -- zero-point motion included "
        "-- 0 when classical: a mode's own set its chain's (absent for a "
        "distribution the person gave); a snapshot set its background's, "
        "where a mode not set apart keeps it (absent where every mode is "
        "set apart), each set-apart mode's own in info.sampling"),
    Row("mode_index_1based", "structure", "given",
        "a mode's own set: which mode, counted as the vibration result "
        "counts it (index_1based) -- of a vibration turned or aligned, as "
        "that vibration numbers it, info.mode_coefficients stating what it "
        "is made of"),
    Row("frequency_cm1", "structure", "given",
        "a mode's own set: the wavenumber its frames were placed for -- the "
        "result's own, the harmonic one at the set's masses (mass_source), "
        "or a scaled one, the unscaled then in result_frequency_cm1; of a "
        "turned or aligned mode, its combination's (info.mode_coefficients)"),
    Row("result_frequency_cm1", "structure", "given",
        "a mode's own set at a scaled frequency: the mode's harmonic "
        "wavenumber before the scale -- as the result states it, or at the "
        "set's masses where they are not the result's; of a turned or "
        "aligned mode, its combination's"),
    Row("zero_point_amplitude_amu12_ang", "structure", "given",
        "a mode's own set: the zero-point amplitude Q_zp = sqrt(hbar / 2 "
        "omega) at frequency_cm1"),
    Row("temperature_k", "structure", "given",
        "the temperature of the state's start -- a thermal or classical "
        "one's, whatever follows it (info.state's steps say what does): for "
        "a mode pumped at random moments its effective temperature, the one "
        "whose thermal state holds the same mean number of quanta; a "
        "snapshot set's background's, where a mode not set apart keeps it"),
    Row("quanta", "structure", "given",
        "a mode's own set of n quanta exactly -- a chain whose one form is a "
        "level: n"),
    Row("mean_quanta", "structure", "derived",
        "a mode's own set: the state's mean number of quanta after every "
        "step info.state records -- a thermal start's own mean is said in "
        "the assumptions row -- in closed form where its chain is a family "
        "(a thermal state's n = 1 / (exp(hbar omega / k_B T) - 1), one "
        "quantum added 2n + 1), sum_n n p_n of its list otherwise"),
    Row("spread_amu12_ang", "structure", "derived",
        "a mode's own set: the r.m.s. of the state the frames sample, "
        "sigma = sqrt(<Q^2>) -- Q_zp sqrt(2n + 1) for a quantum state of "
        "mean n"),
    Row("max_displacement_ang", "structure", "measured",
        "a mode's own set: the outermost move -- the largest single atom's "
        "move at the outermost frames, max_A |R_A - R0_A| = |Q_out| max_A "
        "|L_A| -- the check against a bond length"),
    Row("displacement_ang", "frame", "measured",
        "the frame's plain displacement from frame 0, sqrt(sum_A |R_A - "
        "R0_A|^2) over every atom -- no masses"),
    Row("max_atom_displacement_ang", "frame", "measured",
        "its largest single atom's displacement from frame 0, max_A |R_A - "
        "R0_A|"),
    Row("q_amu12_ang", "frame", "derived",
        "a mode's own set: the frame's position along the mode, the "
        "mass-weighted normal coordinate -- every atom displaced by q L_A, "
        "sum_A m_A |L_A|^2 = 1 over the mass_amu masses; |q| = sqrt(sum_A "
        "m_A |R_A - R0_A|^2), its sign the side of frame 0 it sits on"),
    Row("node_sigma", "frame", "derived",
        "a mode's own set: the same position in units of the state's "
        "spread, q / sigma"),
    Row(WEIGHT_ROW, "frame", "given",
        "the frame's share of the average: sum_f weight_f X_f is the "
        "recipe's estimate of the average of X over the motion the set "
        "samples -- a Gauss rule's weight at its node, 1/N for a snapshot, "
        "0 for a prepended frame 0; a share of the average, not the chance "
        "of finding the molecule at the frame"),
)

#: WHAT FRAMES OF A VIBRATION ASSUME beside the calculation over them
#: (`science/vibrational-averaging.md` § 7, a vibration's frame set's own):
#: the end of every set's ``assumptions`` row the toolkit writes -- a mode's
#: own set's and a snapshot set's -- so no transport surface says it.
_FRAMES_OF_A_VIBRATION = (
    "Frames of a vibration: each is a geometry the electrons cross fast "
    "against the vibration, hbar omega << max(|e - E_F|, Gamma); the "
    "inelastic steps at eV = hbar omega and a strongly coupled level's "
    "polaron shift need the electron-vibration coupling and are not in a "
    "frame average.  The state is the same at every voltage: a bias that "
    "heats the modes the current couples to, or light that pumps them, is "
    "said by an effective temperature, measured, and stated as the set's.")


def assumptions_of_a_mode(state_words: str) -> str:
    """The ``assumptions`` row of a mode's own set (§ 5; science § 7, a
    vibration's frame set's own): the harmonic mode in ``state_words`` --
    its state, as the set states it -- one mode alone, its rule's degree as
    its only error, and what frames of a vibration assume
    (:data:`_FRAMES_OF_A_VIBRATION`)."""
    return ("Harmonic modes: the molecule's position along the mode follows "
            f"its state's distribution -- {state_words} -- the same either "
            "side of equilibrium; a strongly anharmonic mode skews it, which "
            "a harmonic frame set does not carry.  One mode alone: every "
            "other mode stays at the relaxed geometry.  A mode's own set "
            "carries no statistical error, only its rule's degree: its "
            "weights average a response polynomial in the mode's coordinate "
            "exactly up to degree 2m - 1, m the rule's nodes.  "
            + _FRAMES_OF_A_VIBRATION)


#: WHAT A SET IS, by the rows its maker wrote (:func:`_kind_of`).
_MODE_SET, _SNAPSHOT_SET = "mode", "snapshots"

#: THE RULES the toolkit's sets are placed by, as their ``sampling_rule``
#: row names them (§ 5.1): a bell curve's Gauss-Hermite rule -- a thermal
#: or classical state's -- another state's own Gauss rule, snapshots.
_RULE_GAUSS_HERMITE, _RULE_GAUSS, _RULE_MONTE_CARLO = (
    "gauss-hermite", "gauss", "monte-carlo")


def _kind_of(rows) -> Optional[str]:
    """What a set is, by its rows -- the one rule :func:`weights_for_set`
    and :func:`read_frame_set` ask: a snapshot set (:data:`_SNAPSHOT_SET`) by
    its ``samples`` row or its ``monte-carlo`` rule; a mode's own set
    (:data:`_MODE_SET`) by its mode's number, or its frequency and zero-point
    amplitude; else ``None`` -- frames a person built."""
    if rows is None:
        return None
    if rows.value("samples") is not None or str(
            rows.value("sampling_rule") or "") == _RULE_MONTE_CARLO:
        return _SNAPSHOT_SET
    if rows.value("mode_index_1based") is not None or (
            rows.value("frequency_cm1") is not None
            and rows.value("zero_point_amplitude_amu12_ang") is not None):
        return _MODE_SET
    return None



# ----------------------------------------------------------------------- #
#  A run's folder, read as its vibration                                    #
# ----------------------------------------------------------------------- #

class FrameSetError(ValueError):
    """A vibration's frame set, or the vibration it is made from, cannot be
    had -- the message names what is missing and where it is read from
    (§ 1, § 5)."""


#: WHAT A SET WITH NO RECORD OF ITS RELAXATION CANNOT BE, AND WHY -- a
#: transport calculation's citation, which takes its settings from that
#: record (§ 1, `engines/transport.md` § 3.1) -- the one reason every
#: sentence that says a set carries none gives, after naming the relaxation
#: it lacks: a run whose deck or structure records none
#: (:func:`_relaxation_record`), and a vibration not read from its run's
#: folder (:func:`_no_run_said`).
TRANSPORT_CANNOT_CITE = ("a transport calculation, which takes its settings "
                         "from that relaxation, cannot cite the set")

#: THE TWO FORMS a vibration is read from (§ 1), said by every refusal of a
#: path that is neither where both are taken (:func:`vibration_of`); the run
#: door, which takes a folder of its calculation alone, names that one.
#: The result file's two names are the result's reader's
#: (`sidecars.spectra.RESULT_FORMS`).
TWO_FORMS = (f"a vibration is read from a folder of its calculation -- its "
             f"run's (…/01_freq/run-0), its stage's or its own -- or its "
             f"result file in its run ({RESULT_FORMS})")

#: A RESULT FILE IN NO RUN, refused (§ 1; the person, 2026-12-31: *"reading
#: a .json outside a result dir without any sign of additional information
#: is simply not the right way to do it"*) -- its way on the two the doors
#: give: its run's folder, or the file read as a record, as it is
#: (`postprocess.read_spectra_data`, `postprocess.parse`) -- said once,
#: here, after the file's path, by :func:`result_in_its_run`, which every
#: door reading a result by its file asks.
IN_NO_RUN = ("a result file in no run -- a vibration result is read in its "
             "run: name its run's folder (…/01_freq/run-0) or the result "
             "file there; or read this file as a record, as it is -- "
             "postprocess.read_spectra_data for a .spectra.nc, "
             "postprocess.parse for a .spectra.json")


def vibration_of(path):
    """A VIBRATION FROM EITHER OF ITS TWO FORMS (§ 1) -- the one door that
    tells them apart, which `postprocess.vibration` hands on: a folder of
    its calculation through the run door (:func:`vibration_of_run`), read as
    the run it names (:func:`result_file_of`), a result file -- either of
    its two (`sidecars.spectra.result_role_of`), in its run
    (:func:`result_in_its_run`) -- through the result's reader,
    ``result_sha256`` the JSON's either way, ``read_path`` the path as
    given, ``said`` which run was read where the folder was not that run's
    own.  A path that is neither is refused naming both
    (:data:`TWO_FORMS`): not there (`SpectraJsonNotFoundError`, a
    `FileNotFoundError`), a file of another name (`SpectraJsonError`), a
    folder that names no run's result (:class:`FrameSetError`); a result
    file in no run, its way on said (:data:`IN_NO_RUN`) -- by its place
    alone (:func:`_placed_in_its_run`): its run is not read."""
    from .sidecars.spectra import read_vibration_result, result_sha256_of
    if Path(os.fspath(path)).is_dir():
        return _vibration_of_run(path, both_forms=True)
    _placed_in_its_run(path)
    return read_vibration_result(path).vibration(
        read_path=os.fspath(path), result_sha256=result_sha256_of(path))


@dataclass(frozen=True)
class NamedResult:
    """THE VIBRATION RESULT A PATH NAMES (:func:`result_file_of`, § 1):
    ``path`` the result file; ``run`` the run's folder it lies in -- a
    run's own folder, or a run of points' root -- where a folder was named,
    ``None`` for a result file named, read itself in its run; ``said``
    which run was read, one sentence, where the folder named is not that
    run's own (a
    call's or a point's folder in it, its stage's, its calculation's), else
    nothing (the user, 2026-12-02: *"it has to be explicit. I don't like
    implicit operations"*); ``reading`` the one reading of the run of points
    the result belongs to (`continuation`'s), for a folder named as for a
    result file (`runstatus.run_reading`) -- each call's state, which a
    view of its Raman says a call by -- ``None`` for a run of one;
    ``run_state`` the run's state as the resolution read it, never read
    again -- a folder's by `continuation.run_result` or `stage_result`, a
    result file's from its run's answer -- what a sentence says *yet* by
    (`spectra.results.phases_of`, `engines/vibration.md` § 4.9);
    ``run_answer`` that answer, a result file's (`runstatus.run_answer`),
    which the Spectra page's load serves beside the file."""
    path: Path
    run: Optional[Path] = None
    said: Tuple[str, ...] = ()
    reading: Any = None
    run_state: Optional[str] = None
    run_answer: Optional[Dict[str, Any]] = None

    @contextmanager
    def refusals_name_the_run(self):
        """EVERY REFUSAL AFTER THE RESOLUTION SAYS WHICH RUN WAS READ, first
        (§ 1; the user, 2026-12-02: a refusal after a folder's resolution
        names the run too) -- around every read of the run a folder named:
        what a reader refuses inside it, words first (any refusal whose
        first argument is its text), is raised on as the very same refusal
        -- its type, its marks and its trace kept -- its words led by
        :attr:`said`'s sentence, *read CO2/01_freq/run-1, the stage's newest
        run: CO2.spectra.json cites CO2.optical.nc, which is not beside
        it*, so the person looks in the run that was read.  Nothing is
        added where the run's own folder or a result file was named (no
        sentence), nor twice where two of these hold one read.  Asked by
        the vibration's run door (:func:`vibration_of_run`), the frame-set
        doors (:func:`frameset_from_mode`, :func:`frameset_from_result`),
        the views
        (`postprocess.raman_view`, `postprocess.infrared_view`) and the
        export (`spectra.export`)."""
        try:
            yield self
        except Exception as exc:
            words = exc.args[0] if exc.args else None
            if (self.said and isinstance(words, str)
                    and not words.startswith(self.said[0])):
                exc.args = (f"{self.said[0]}: {words}", *exc.args[1:])
            raise


class SeveralResultsRefused(FrameSetError):
    """A FOLDER THAT NAMES NO ONE RUN'S RESULT (§ 1): a displacement
    sweep's calculation folder, or one of its own outside its stages -- its
    stages each a run of its own, whether or not one has run yet
    (`engines/vibration.md` § 5.9).  ``fact`` says so without a way on,
    for a door whose way on is its own (the export's, `spectra.export`);
    the message adds the vibration doors' -- name one stage's folder or a
    run's."""

    def __init__(self, message: str, *, fact: str):
        super().__init__(message)
        self.fact = fact


def result_file_of(path) -> NamedResult:
    """THE RESULT FILE A PATH NAMES, and which run was read (§ 1) -- the one
    rule, which :func:`vibration_of`, the run door (:func:`vibration_of_run`),
    the views' doors (`postprocess.raman_view`, `postprocess.infrared_view`)
    and the export (`spectra.export.result_path`) ask: a folder of a
    vibration calculation, the result of the run it names
    (:func:`_result_in_folder`) -- a folder inside a run, that run; a
    stage's folder, the stage's newest run; the calculation's folder, its
    first stage's newest run -- the run said where it is not the folder named;
    a result file, itself, in its run (:func:`result_in_its_run`).  A path
    that is neither is refused naming both (:data:`TWO_FORMS`), as
    :func:`vibration_of` says; what a folder is refused for,
    :func:`_result_in_folder` says.  The export, handed any file of a
    calculation, asks this of the folder the file lies in
    (`model/datafiles.md` § 5a, ``asked_at``); the vibration doors ask it of
    the path as given."""
    if Path(os.fspath(path)).is_dir():
        return _result_in_folder(path, both_forms=True)
    return result_in_its_run(path)


def result_in_its_run(path, *, run_of_points=None) -> NamedResult:
    """A RESULT FILE, READ IN ITS RUN (§ 1) -- :func:`result_file_of`'s
    rule for a file, which the Spectra page's load asks too: a result file
    in a run (:func:`_placed_in_its_run`, its refusals), itself, with the
    one reading of the run of points it belongs to
    (`runstatus.run_reading`'s ``reading``; ``run_of_points`` the
    `runstatus.RunReading` where the caller read it already), ``None`` for
    a run of one, and how its run is doing, asked once of the one door on
    that reading (`runstatus.run_answer`) -- its state the named result's
    ``run_state``."""
    from .jobset.runstatus import run_answer, run_reading
    file, _run = _placed_in_its_run(path)
    got = run_of_points if run_of_points is not None else run_reading(file)
    reading = None if got is None else got.reading
    answer = run_answer(file, reading=reading)
    return NamedResult(path=file, reading=reading,
                       run_state=answer["state"], run_answer=answer)


def _placed_in_its_run(path) -> Tuple[Path, Path]:
    """A RESULT FILE AND ITS RUN'S FOLDER, BY ITS PLACE ALONE -- reading
    nothing of the run (`execution/runs-of-points.md` § 6, its run read once
    per answer, by the door that needs it): either of its two
    (`sidecars.spectra.result_role_of`), at its run's root on the label --
    the one place a run's result lies, whichever kind of run, a run of one
    or a run of points (`runs.on_label_at`; `calcdirs.Where`'s
    ``run_folder``).  Refused by name: a path not there
    (`SpectraJsonNotFoundError`, a `FileNotFoundError`) or a file of another
    name (`SpectraJsonError`), naming both forms (:data:`TWO_FORMS`); a
    result file in no run -- a copy elsewhere, an export's output, a
    stage's or a calculation's folder, a folder below a run's root, one of
    its calls' among them -- its way on the run's folder or the file read as
    a record, as it is (:data:`IN_NO_RUN`, `SpectraJsonError`)."""
    from .calcdirs import where
    from .runs import on_label_at
    from .sidecars.spectra import (SpectraJsonError, SpectraJsonNotFoundError,
                                   result_role_of)
    file = Path(os.fspath(path))
    if not file.exists():
        raise SpectraJsonNotFoundError(
            f"no file or folder at {str(file)!r} -- {TWO_FORMS}")
    role = result_role_of(file)
    if role is None:
        raise SpectraJsonError(f"{file.name}: not a vibration result -- "
                               f"{TWO_FORMS}")
    run = where(file.parent).run_folder
    found = on_label_at(run, role) if run is not None else None
    if found is None or Path(found).resolve() != file.resolve():
        raise SpectraJsonError(f"{file}: {IN_NO_RUN}")
    return file, Path(run)


def vibration_of_run(run_folder):
    """A FOLDER OF A VIBRATION CALCULATION, READ AS ITS RUN'S VIBRATION
    (§ 1) -- the one door from a run's folder to its `vibration.Vibration`,
    any other folder of the calculation read as the run it names
    (:func:`result_file_of`): its result read through the result's reader,
    with what only the run knows -- ``run`` the run's folder,
    ``result_sha256`` the result JSON's, and frame 0's
    ``relaxation_calculation``, the record of the relaxation its geometry
    came from (:func:`_relaxation_record`), or ``relaxation_said``, why
    there is none; ``said`` which run was read, where the folder named is
    not its own.  ``read_path`` the folder, as given.

    Refused by name (:class:`FrameSetError`), the way on naming the run's
    folder, the one form it reads -- the command line and the page ask it:
    what :func:`_result_in_folder` refuses, and what the result's reader
    refuses (a result of an older schema among it)."""
    return _vibration_of_run(run_folder, both_forms=False)


def _vibration_of_run(run_folder, *, both_forms: bool):
    """:func:`vibration_of_run`, its refusals' way on naming the run's
    folder alone or, where the door asking takes both (:func:`vibration_of`),
    the two forms; each refusal after the resolution saying which run was
    read first (:meth:`NamedResult.refusals_name_the_run`)."""
    named = _result_in_folder(run_folder, both_forms=both_forms)
    with named.refusals_name_the_run():
        return _vibration_of_named(named, run_folder)


def _vibration_of_named(named: NamedResult, run_folder):
    """The run's vibration, from the result ``named`` -- a folder's
    (:func:`_result_in_folder`), ``run_folder`` the folder as given -- with
    what only the run knows (:func:`vibration_of_run`); or, ``named`` of no
    run's folder (``run`` none: a result file read in its run,
    :func:`result_in_its_run`), the file itself, ``run_folder`` the file,
    with none of it -- as a script's `vibration(path)` reads a file (§ 1,
    *What a set says of its provenance*).  Refused as
    :class:`FrameSetError` either way."""
    from .runs import run_of
    from .sidecars.spectra import (SpectraJsonError, parse_spectra_json,
                                   result_sha256_of)
    from .siesta.vibration_phases import (force_constants_call,
                                          relaxation_call)
    folder, result = named.run, named.path
    if folder is not None:
        # THE RUN WHOSE DECK MEASURED THE FORCE CONSTANTS: the run's
        # folder -- PySCF's one run -- or, a run of points' root, its
        # force-constant call (`vibration_phases.force_constants_call`).
        own = run_of(folder)
        run = own or run_of(force_constants_call(folder))
        # ...AND THE ONE WHOSE DECK RELAXED THE STRUCTURE (§ 1): PySCF's
        # one run, which relaxes before it measures, or a run of points'
        # `relax` call -- its own, or one taken over
        # (`vibration_phases.relaxation_call`).
        relaxed_by = own or run_of(relaxation_call(folder))
        if run is None:
            raise FrameSetError(
                f"{folder}: holds {result.name} but no run that measured it")
    try:
        res = parse_spectra_json(result)
    except SpectraJsonError as exc:
        # THE READER'S WORDS, which name the file once.
        raise FrameSetError(str(exc)) from exc
    try:
        v = res.vibration(read_path=os.fspath(run_folder),
                          result_sha256=result_sha256_of(result))
    except ValueError as exc:
        raise FrameSetError(f"{result.name}: {exc}") from exc
    if folder is None:
        return v
    calculation, why = _relaxation_record(relaxed_by, run, res)
    return replace(v, run=folder, relaxation_calculation=calculation,
                   relaxation_said=why, said=named.said)


def _run_words(calculation: Path, folder: Path) -> str:
    """A folder of a calculation as a sentence names it: the calculation's
    folder's name and the path below it as the ledger and `prep` spell it
    (`jobset.ledger.rel_to`) -- ``CO2/01_freq/run-0``."""
    from .jobset.ledger import rel_to
    return (Path(calculation.name) / rel_to(calculation, folder)).as_posix()


def _result_in_folder(folder, *, both_forms: bool) -> NamedResult:
    """THE RESULT OF THE RUN A FOLDER OF A VIBRATION CALCULATION NAMES (§ 1;
    the user, 2026-12-02: *read that run, and say which*) -- the export's
    one rule (`engines/vibration-raman.md` § 2, *the run the path names*): a
    folder inside a run -- its own, a call's or a point's -- that run
    (`calcdirs.where`'s ``run_folder``); a stage's folder or one inside it
    outside its runs, the stage's newest run; the calculation's folder, or one
    of its own, its first stage's newest run -- a stage alone, or one its
    *Refine Raman* stages refine -- each run's state read first, then its
    result, through the one function every reader of a run's result asks
    (`continuation.run_result` for a run named, `continuation.stage_result`
    for a stage's newest; the result on the label, `runs.on_label_at`: a
    run's own folder, or a run of points' root,
    `engines/vibration-siesta-run.md` § 2): a run holding its result read
    going or ended.  ``said``, which run was read, where it is not the
    folder named.

    Refused (:class:`FrameSetError`): a file, or nothing there -- the run
    door reads a folder, the way on naming the folder of the run a file
    lies in; a folder no run of ours lies in, or whose calculation's
    description or own record does not read -- the way on naming the run's
    folder alone or, ``both_forms``, the two forms; a calculation of
    another kind; a calculation whose records do not open; a displacement
    sweep's own folder, its stages each a run of its own
    (:class:`SeveralResultsRefused`, by the sweep's one rule,
    `displacement_sweep.why_no_sweep`); a folder of a stage the description
    no longer holds, or a run in it -- its runs' state is read through the
    description -- in one sentence (:func:`_stage_not_held`); a stage with
    no run yet; a run that holds no result, named, with the state
    `continuation.run_result` answered, in its pair's sentence (the kind
    table's ``no_result``: :func:`no_result_words`,
    :func:`pyscf_no_result_words`)."""
    from .calculation import open as open_calculation
    from .identity import stage_name
    from .jobset.continuation import run_result, stage_result, unreadable
    from .jobset.errors import PrepError
    from .jobset.materialize import latest_attempt
    from .jobset.naming import stage_home
    from .kind_table import kind
    from .runs import place_of
    given = Path(os.fspath(folder))
    if not given.is_dir():
        # THE RUN DOOR READS A FOLDER: a file is named by the folder of the
        # run it lies in, said where there is one.
        lies_in = (place_of(given.parent).where.run_folder
                   if given.exists() else None)
        raise FrameSetError(
            (f"no folder at {folder}" if not given.exists() else
             f"{folder} is a file, not a folder")
            + (f": name the folder of the run it lies in, {lies_in}"
               if lies_in is not None else
               ": name the folder of the vibration run whose modes are read "
               "(…/01_freq/run-0)"))
    place = place_of(given)
    if not place.ours or place.problem:
        # WHY IT IS NO RUN, in the run door's words: a calculation whose
        # description does not read says so, naming its way out -- and so
        # does a folder whose own record does not read (`runs.place_of`).
        raise FrameSetError(
            f"{folder}: no run can be read here -- {place.problem}"
            if place.problem else
            f"{folder}: no run of ours -- "
            + (TWO_FORMS if both_forms else
               "name the folder of the vibration run whose modes are read "
               "(…/01_freq/run-0)"))
    at, task = place.where, place.task
    calculation = Path(at.root).resolve()
    if task.calculation != "vibration":
        raise FrameSetError(f"{calculation.name} is "
                            f"{kind(task.calculation).with_article}, not "
                            f"{kind('vibration').with_article}")
    here = given.resolve()
    try:
        # THE CALCULATION, opened once: a run's state is read in it.
        calc = open_calculation(calculation)
    except unreadable() as exc:
        raise FrameSetError(f"{folder}: no run can be read here -- "
                            f"{exc}") from None
    if at.stage is not None:
        stage = stage_name(at.stage)
    else:
        # THE CALCULATION'S FOLDER, or one of its own: its first stage --
        # a displacement sweep, by the sweep's one rule, names no one
        # result: its stages each a run of its own
        # (`engines/vibration.md` § 5.9).
        # Its stages that compute their own force constants, asked of
        # the calculation as prep resolves it -- a Refine Raman stage
        # takes the first stage's over and is none of them
        # (`engines/vibration-raman.md` § 3).
        from .spectra.displacement_sweep import sweep_stages, why_no_sweep
        stages = sweep_stages(calc)
        if why_no_sweep(calc) is None:
            # THE FACT, true before any stage has run: several stages,
            # each a run of its own -- so no one result is the folder's.
            fact = (f"{calculation.name} sweeps the displacement over "
                    f"{len(stages)} stages, each a run of its own")
            raise SeveralResultsRefused(
                f"{fact} -- name one: a stage's folder (its newest run is "
                f"read) or a run's", fact=fact)
        stage = stages[0]
    try:
        home = stage_home(calculation, task, stage).dir
    except PrepError:
        # A STAGE THE DESCRIPTION NO LONGER HOLDS: its runs' state is read
        # through the description, so neither its folder nor a run in it
        # reads (the person, 2026-12-30: a case nobody makes, refused).
        raise _stage_not_held(calculation, here, stage) from None
    if at.run_folder is not None:
        # A FOLDER INSIDE A RUN names that run -- its own, a call's, a
        # point's: its state first, then its result.
        run = Path(at.run_folder).resolve()
        why = None if here == run else (
            f"the run {_run_words(calculation, here)} lies in")
        try:
            got = run_result(calc, stage, run, ROLE_SPECTRA)
        except unreadable() as exc:
            # ITS STATE CANNOT BE READ: nothing follows it.
            raise FrameSetError(_no_result_at(calculation, task.label, run,
                                              None, str(exc))) from None
    else:
        # THE STAGE'S NEWEST RUN: its state first, then its result.
        try:
            got = stage_result(calc, stage, ROLE_SPECTRA)
        except unreadable() as exc:
            # ITS STATE CANNOT BE READ: nothing follows it, said of that run.
            raise FrameSetError(_no_result_at(
                calculation, task.label, latest_attempt(home), None,
                str(exc))) from None
        if got.run is None:
            raise FrameSetError(f"{_run_words(calculation, home)} has no run "
                                f"yet: there is no result to read")
        run = Path(got.run).resolve()
        why = ("the stage's newest run" if here == Path(home).resolve()
               else f"the newest run of the stage "
                    f"{_run_words(calculation, here)} lies in"
               if at.stage is not None
               else f"the newest run of {calculation.name}'s first stage")
    if got.path is None:
        # WHY NONE, by the pair's own part (the kind table's ``no_result``,
        # `execution/architecture.md` § 3.3), handed the run's answer whole.
        from .kind_table import part_of
        raise FrameSetError(part_of(task.calculation, str(task.engine),
                                    "no_result")(calc, got))
    return NamedResult(
        path=got.path, run=run,
        said=() if why is None else (
            f"read {_run_words(calculation, run)}, {why}",),
        reading=got.reading, run_state=got.state)


def _stage_not_held(calculation: Path, here: Path,
                    stage: str) -> FrameSetError:
    """A FOLDER OF A STAGE THE DESCRIPTION NO LONGER HOLDS -- the stage's
    own, or a run's in it -- refused in one sentence, naming the folder
    named (§ 1): its runs' state is read through the description."""
    return FrameSetError(
        f"{_run_words(calculation, here)} is a folder of the stage {stage}, "
        f"which {calculation.name}'s description no longer holds -- put the "
        f"stage back in the description to read its runs")


def no_result_words(calc, got) -> str:
    """WHY A SIESTA VIBRATION'S RUN HOLDS NO RESULT, NAMED, in its state's
    words (§ 1) -- ``calc`` the calculation as its verb opened it, ``got``
    the run's answer whole as `continuation.run_result` answered its caller
    (its state and detail and, a run of points, its one reading), never
    read again here: *pending*, its state's own way on; where its force
    constants are in hand -- the one predicate over ``got.reading``'s rows
    (`siesta.vibration_phases.force_constants_in_hand`) -- and it is
    launched and its stage's newest run (`materialize.latest_attempt`), the
    `jobset consolidate` line that writes it (`execution/job-system.md`
    § 5.3, *the definite rule*); else *queued* or *running*, it is written
    once its force constants are in hand (`engines/vibration-siesta-run.md`
    § 8); ended, it ended without one -- its session log saying why, or,
    not its stage's newest run, that run named; any other, its state cannot
    be read.  The run named one way, the calculation's name and the path
    below it (:func:`_run_words`).  The SIESTA pair's ``no_result`` part
    asks it (`spectra.ladder_line`)."""
    from .calcdirs import where
    from .identity import stage_name
    from .jobset.commands import command
    from .jobset.materialize import latest_attempt
    from .parse.dirs.job import FINAL_STATES, NOT_ENDED_STATES
    from .siesta.vibration_phases import force_constants_in_hand
    calculation, run = Path(calc.base), Path(got.run)
    stage = stage_name(str(where(run).stage))
    newest = latest_attempt(calc.home(stage).dir)
    is_newest = (newest is not None
                 and Path(newest).resolve() == run.resolve())
    way = None
    if got.state != "pending" and got.state in (*NOT_ENDED_STATES,
                                                *FINAL_STATES):
        rows = got.reading.rows if got.reading is not None else ()
        if is_newest and force_constants_in_hand(rows):
            line = command("consolidate", base=calc.base,
                           flags=("--stage", stage))
            way = f"{line} writes it from its calls"
        elif got.state in NOT_ENDED_STATES:
            way = "it is written once its force constants are in hand"
        elif not is_newest and newest is not None:
            way = (f"it ended without one; its stage's newest run is "
                   f"{_run_words(calculation, newest)}")
    return _no_result_at(calculation, calc.task.label, run, got.state,
                         got.detail, way=way)


def pyscf_no_result_words(calc, got) -> str:
    """WHY A PYSCF VIBRATION'S RUN HOLDS NO RESULT, NAMED, in its state's
    words (§ 1) -- ``got`` as :func:`no_result_words` takes it: *pending*,
    its state's own way on; not ended, its script writes it as it starts
    (`engines/vibration.md` § 4.1); ended, it ended without one, its session
    log saying why; any other, its state cannot be read.  The PySCF pair's
    ``no_result`` part asks it (`spectra.ladder_line`)."""
    from .parse.dirs.job import NOT_ENDED_STATES
    return _no_result_at(Path(calc.base), calc.task.label, Path(got.run),
                         got.state, got.detail,
                         way=("its script writes it as it starts"
                              if got.state in NOT_ENDED_STATES else None))


def _no_result_at(calculation: Path, label: str, run: Path,
                  state: Optional[str], detail: str, *,
                  way: Optional[str] = None) -> str:
    """THE ONE SENTENCE OF A RUN THAT HOLDS NO VIBRATION RESULT (§ 1), of
    the calculation at ``calculation``, its label ``label`` -- each pair's
    composer's, with its way on ``way``, and the run door's, which may hold
    no opened calculation: *pending*, its state and its own words; not
    ended, *yet*, its state and ``way``; ended, its state, its detail and
    ``way`` -- *it ended without one; the run's session log says why*
    where none is given; any other state -- ``unreadable``, or ``None``
    where the caller could read none, ``detail`` then saying why -- its
    state cannot be read."""
    from .parse.dirs.job import FINAL_STATES, NOT_ENDED_STATES
    from .runfiles import compose
    run_named, result = (_run_words(calculation, run),
                         compose(label, ROLE_SPECTRA))
    if state == "pending":
        return (f"{run_named} holds no vibration result yet ({result}): its "
                f"state is pending ({detail})")
    if state in NOT_ENDED_STATES:
        return (f"{run_named} holds no vibration result yet ({result}): its "
                f"state is {state} -- {way}")
    if state in FINAL_STATES:
        return (f"{run_named} holds no vibration result ({result}): its state "
                f"is {state} ({detail}) -- "
                + (way or "it ended without one; the run's session log says "
                          "why"))
    return (f"{run_named} holds no vibration result ({result}), and its "
            f"state cannot be read: {detail}")


def _relaxation_record(relaxed_by, run, res
                       ) -> Tuple[Optional[Dict[str, Any]], str]:
    """THE RECORD OF THE RELAXATION a vibration run's geometry came from
    (§ 1, `v.relaxation_calculation`; `engines/vibration.md` § 5.10 ③) and,
    where there is none, why: the run that relaxed it, ``relaxed_by`` -- a
    run of points' `relax` call, PySCF's one run -- its own deck's record
    (`runs.view_of`), the deck named as the run door names it; a
    structure stated already relaxed states its own -- the calculation's
    structure beside it, its ``info.calculation``.  WHETHER IT WAS STATED
    RELAXED is what the run's own result ``res`` states
    (``relaxation.already_relaxed``, written on either engine) -- never the
    description as it stands now, which may have changed since, nor a
    SIESTA deck's block, which a PySCF deck has none of."""
    from .identity import as_typed
    from .runs import structure_path, view_of
    from .workingcopy_structure import StructureCodec
    if not (res.relaxation or {}).get("already_relaxed"):
        own = ((view_of(relaxed_by).info or {}).get("calculation")
               if relaxed_by is not None else None)
        return own, ("" if own is not None else
                     f"{run.label}'s run does not record the settings it "
                     f"relaxed the structure with (a PySCF run's input "
                     f"records none), so a frame set made from it carries "
                     f"none, and "
                     f"{TRANSPORT_CANNOT_CITE}")
    path = structure_path(run.place.task, run.place.root)
    stated = (StructureCodec().load(path).info or {}).get(
        "calculation") if path is not None else None
    if stated is None:
        from .template import setting_label
        return None, (
            f"{run.label} ran with {setting_label('already_relaxed')} on, and its "
            f"structure carries no record of the relaxation it came from, so a "
            f"frame set made from it carries none, and "
            f"{TRANSPORT_CANNOT_CITE} -- save the "
            f"structure from its relaxation run (the Results tab, or "
            f"`{as_typed('xv2xyz', '--from-run')}`) and run the vibration "
            f"from it")
    return stated, ""


# ----------------------------------------------------------------------- #
#  The one writer                                                          #
# ----------------------------------------------------------------------- #

@dataclass(frozen=True)
class Written:
    """What :func:`write_frame_set` wrote (§ 5): ``path`` the pair's
    ``.xyz``, ``n_frames`` its frames -- a prepended frame 0 among them --
    and ``said`` what the writer said."""
    path: Path
    n_frames: int
    said: Tuple[str, ...] = ()



def _keeps_background(motion) -> bool:
    """Whether an included mode keeps the motion's background -- the chain
    or distribution every mode was bound to -- not set apart: the
    background said in the ``assumptions`` row, and the ``quantum`` and
    ``temperature_k`` rows written (§ 5.1: "a snapshot set its
    background's, where a mode not set apart keeps it")."""
    return any(k not in motion.set_apart for k in motion.distributions)


def _assumptions_of_snapshots(snaps, imaginary: Sequence[int]) -> str:
    """A snapshot set's ``assumptions`` row (§ 5; science § 7, a
    vibration's frame set's own): harmonic modes, each mode's state -- the background where an
    included mode keeps it, each mode set apart in its own words -- their
    independence, every mode not included at the
    relaxed geometry, the ``imaginary`` ones (no harmonic state) named, a
    finite set's statistical error, and what frames of a vibration assume
    (:data:`_FRAMES_OF_A_VIBRATION`)."""
    motion = snaps.motion
    apart = motion.set_apart_modes
    if _keeps_background(motion):
        kept = motion.background_words
        states = (f"the modes not set apart {kept}; set apart: {apart}"
                  if apart else f"every included mode {kept}")
    else:
        states = f"each mode set apart: {apart}"
    every = sorted(int(k) for k in snaps.mode_index_1based) == sorted(
        m.index_1based for m in motion.vibration.modes)
    pairs = (", averaged in mirrored pairs" if snaps.antithetic else "")
    out = ("Harmonic modes: each mode's coordinate follows its state's "
           f"distribution -- {states} -- and the modes move independently"
           + ("" if every else
              "; every mode not included stays at the relaxed geometry"
              + (f" (imaginary, no harmonic state: "
                 f"{', '.join(str(k) for k in imaginary)})" if imaginary
                 else ""))
           + f".  A finite set of {snaps.samples} snapshots{pairs}: its "
           "average carries a statistical error, which the analysis of its "
           "results computes (Snapshots.standard_error).  "
           + _FRAMES_OF_A_VIBRATION)
    return out


def _background_record(motion) -> Dict[str, Any]:
    """The motion's background as a snapshot set records it (§ 5): its chain
    as given or its distribution's family and numbers, the temperature its
    start took and where from, and whether it is classical -- a distribution
    of a person's own class refused by name (`Distribution.to_record`)."""
    b = motion.background
    made = ({"chain": b.to_record()} if motion.background_is_chain
            else {"distribution": b.to_record()})
    return {**made, "temperature_k": motion.temperature_k,
            "temperature_from": motion.temperature_from,
            "classical": bool(motion.classical)}


def _sampling_of(snaps) -> Dict[str, Any]:
    """A snapshot set's ``info.sampling`` (§ 5): everything that made its
    frames -- the modes, the background, each mode's state's record
    and its frequency, how the modes were chosen, the modes left out, the
    motion's notes, whether its snapshots are mirrored pairs -- and each
    frame's coordinate along each mode, indexed as the set is written; read
    back by :func:`read_frame_set`, each record bound again."""
    motion = snaps.motion
    states = {str(k): {**d.to_record(),
                       "frequency_cm1": float(d.mode.frequency_cm1)}
              for k, d in motion.distributions.items()}
    return {
        "modes": [int(k) for k in snaps.mode_index_1based],
        "background": _background_record(motion),
        "frequency_scale": float(motion.vibration.frequency_scale),
        "states": states,
        "set_apart": [int(k) for k in motion.set_apart],
        "mode_selection": list(motion.chosen_by),
        "left_out": [int(k) for k in motion.left_out],
        "notes": list(motion.notes),
        "antithetic": bool(snaps.antithetic),
        "q_amu12_ang": [[float(x) for x in row]
                        for row in snaps.q_amu12_ang]}


def _row(row: Row, value: Any) -> Dict[str, Any]:
    """A row the writer writes in the vocabulary (§ 5.1): its unit where
    the name carries none, its meaning as its note."""
    return {"name": row.name, "value": value, "unit": row.unit_written,
            "note": row.means}


def _measured(positions, f: int) -> Dict[str, float]:
    """Frame ``f``'s measured moves from frame 0, from the coordinates alone
    (§ 5.1): its plain displacement over every atom and its largest single
    atom's (`vibration._largest_of_geometries`, the one rule) -- the
    writer's own frame rows beside the weight, by these keys
    (:func:`_writers_own`)."""
    import numpy as np
    from .vibration import _largest_of_geometries
    p = np.asarray(positions, dtype=float)
    moves = np.linalg.norm(p[f] - p[0], axis=1)
    return {"displacement_ang": float(np.sqrt(np.sum(moves ** 2))),
            "max_atom_displacement_ang": float(
                _largest_of_geometries(p[[0, f]], ())[0][1])}


def _provenance_of(v) -> Dict[str, Any]:
    """WHERE A SET'S MODES CAME FROM (§ 5, § 5.1), the writer's own
    structure rows by these keys (:func:`_writers_own`): the vibration run's
    folder in the projects tree, its result JSON's sha256 (§ 1), the
    vibration's masses in its own words (`Vibration.mass_source`: the
    standard atomic weights, or each atom `with_masses` set), and the factor
    its frequencies were scaled by where they were -- ``None`` where it
    states none."""
    from .projects import address
    return {"vibration_run": None if v.run is None else address(v.run),
            "vibration_result_sha256": v.result_sha256,
            "mass_source": v.mass_source,
            "frequency_scale": (None if float(v.frequency_scale) == 1.0
                                else float(v.frequency_scale))}


def _writers_own(v, positions) -> List[str]:
    """THE ROWS THE WRITER WRITES ITSELF, which a person's row may not name
    wherever it is given (§ 5): each frame's weight and measured moves
    (:func:`_measured`'s keys) and the set's provenance
    (:func:`_provenance_of`'s keys) -- read off the two builders, so a row
    one of them gains is refused by name with it."""
    return [WEIGHT_ROW, *_measured(positions, 0), *_provenance_of(v)]



def _checked_target(path) -> Path:
    """THE PAIR'S NAME, asked before anything is read or written (§ 5): a
    name the codec writes, and no pair already there -- a calculation
    citing it is pinned to it.  Refused by name (:class:`FrameSetError`)."""
    from .sidecars.molstruct import sidecar_path_for
    from .workingcopy_structure import StructureCodec
    out = Path(os.fspath(path))
    refused = StructureCodec.refused_name(out)
    if refused is not None:
        raise FrameSetError(refused)
    taken = [p for p in (out, sidecar_path_for(out)) if p.exists()]
    if taken:
        raise FrameSetError(
            f"{', '.join(p.name for p in taken)} already "
            f"{'exists' if len(taken) == 1 else 'exist'} -- a pair is never "
            f"written over, since a calculation citing it is pinned to it: "
            f"choose another name")
    return out


#: What a mode's set read back with no state for its mode needs to be written
#: again -- read without its vibration, or one that records no state (§ 5).
_GIVE_ITS_STATE = (
    "the frames were read back with no state for their mode -- without their "
    "vibration (given it, read_frame_set(path, vibration=v) binds their "
    "state again), or read from a set that records none (written "
    "again as a person's frames: write_frame_set(path, f.positions_ang, "
    "f.weights, vibration=v, rows=...))")

#: What a snapshot set read back without its vibration needs to be written
#: again.
_GIVE_ITS_VIBRATION = (
    "a set read back without its vibration is written again once its "
    "vibration is given: read_frame_set(path, vibration=v)")

def _no_run_said(read_path) -> str:
    """WHAT A SET OF A VIBRATION NOT READ FROM ITS RUN'S FOLDER SAYS (§ 1,
    *What a set says of its provenance*), in short sentences: it names no
    vibration run and carries no record of its relaxation, so a transport
    calculation cannot cite it, by the one reason
    (:data:`TRANSPORT_CANNOT_CITE`); why -- read from its file,
    ``read_path`` -- and the way to one it can cite: its run's folder
    read."""
    file = Path(os.fspath(read_path)) if read_path else None
    head = ("this frame set names no vibration run and carries no record "
            f"of its relaxation, so {TRANSPORT_CANNOT_CITE}: ")
    return (f"{head}the vibration was not read from its run's folder"
            + (f" but from {file.name}" if file is not None else "")
            + ". To write one it can cite, read the run's folder, "
              "vibration(run_folder).")


#: WHAT A PERSON'S WEIGHTS ARE, said after what is wrong with the ones
#: given -- a weight that is no number, or a sum off 1 (§ 5).
_A_PERSONS_WEIGHTS = (
    "the weights given are each frame's share of the average -- one finite "
    "number per frame, summing to 1 (model/structure.md 2.2f)")


def write_frame_set(path, frames=None, weights=None, *, vibration=None,
                    rows=(), frame_rows=(), frame0_rows=None) -> Written:
    """THE ONE FRAME-SET WRITER (§ 5), in two forms:
    ``write_frame_set(path, frames)`` for the recipes -- ``frames`` a
    `vibration.Frames` (a mode's own set) or a `vibration.Snapshots`, which
    bring their vibration, their state and their rows -- and
    ``write_frame_set(path, positions_ang, weights, *, vibration, rows=(),
    frame_rows=(), frame0_rows=None)`` for a person's own frames: ``rows``
    and each of ``frame_rows`` (one list per frame given) rows ``{name,
    value, unit, note}`` (`model/structure.md` § 2.2d), ``frame0_rows`` the
    person's rows for a frame 0 the writer prepends.

    Frame 0 is the relaxed geometry -- a recipe's own (an odd rule's node,
    or prepended at weight 0), or a person's first frame where it stands
    within the structure's rule of two places (``SAME_PLACE_ANG``, a pair's
    six decimals), written as ``vibration.displaced({})`` exactly, else
    prepended at weight 0.  Every
    set gets each frame's measured rows and ``weight``, the provenance rows,
    the masses, frame 0's ``info.calculation``, an ``assumptions`` row (a
    recipe's; a person's own) and § 5.1's rows of what made it; a snapshot
    set its ``info.sampling``.  Through the structure's one writer; returns
    :class:`Written`.

    Refused by name (:class:`FrameSetError`): a pair already at ``path``
    (a calculation citing it is pinned to it), a name the codec does not
    write, a mode's set read back with no state for its mode (without its
    vibration, or read from a set that records none) or a snapshot set read
    back without its vibration, a recipe's state that records nothing to bind
    again (a distribution of a person's own class), a person's set read back (a
    :class:`FrameSet`, written
    again as a person's frames), a person's frames without their weights or
    vibration, frames not ``(frames, atoms, 3)`` over the vibration's atoms,
    or with as many weights or frame rows as frames not, a person's row --
    in ``rows``, ``frame_rows`` or ``frame0_rows`` -- that is no mapping or
    is named like one of the writer's own (:func:`_writers_own`), a
    person's weight that is no finite number (`units.finite_number`,
    `model/datafiles.md` § 2c: a truth value, a text, NaN or an infinity
    none), named before anything is built, weights summing off 1 (`frameset`,
    `model/structure.md` § 2.2f), a set of one frame, a recipe's frames
    given what it brings.
    Said, never refused: a person's frames moving a held atom, a set with
    no record of the relaxation its geometry came from, a person's set
    stating no ``assumptions`` row, a person's frame row absent at a
    prepended frame 0, ``frame0_rows`` given where the first frame is frame
    0 itself."""
    import numpy as np
    from .frameset import read
    from .structure import (SAME_PLACE_ANG, AtomChannel, atom_words,
                            farthest_apart, frame_words)
    from .distribution import Gaussian, rule_nodes
    from .vibration import Frames, Snapshots, Vibration
    from .workingcopy_structure import StructureCodec

    out = _checked_target(path)
    if isinstance(frames, FrameSet):
        raise FrameSetError(
            "a person's set read back is written again as a person's "
            "frames: write_frame_set(path, fs.positions_ang, fs.weights, "
            "vibration=v, rows=..., frame_rows=...), leaving out the "
            "writer's own rows (each frame's weight and measured moves, the "
            "provenance)")
    said: List[str] = []
    stated: Dict[str, Any] = {}          # the structure's rows, by name
    per_frame: List[Dict[str, Any]] = []  # each frame's recipe rows
    sampling = None
    state_record = None
    recipe = isinstance(frames, (Frames, Snapshots))
    if recipe:
        if weights is not None or vibration is not None or rows \
                or frame_rows or frame0_rows is not None:
            raise FrameSetError(
                "a recipe's frames bring their own vibration, weights and "
                "rows: write_frame_set(path, frames) -- a person's frames "
                "are write_frame_set(path, positions_ang, weights, *, "
                "vibration, ...)")
        if isinstance(frames, Frames):
            d = frames.mode_distribution
            if d is None:
                raise FrameSetError(_GIVE_ITS_STATE)
            try:
                state_record = d.to_record()
            except ValueError as exc:
                raise FrameSetError(
                    f"{exc} -- its set could not be read back with its "
                    f"state") from exc
            v = d.mode._v
            positions = np.asarray(frames.positions_ang, dtype=float)
            w = np.asarray(frames.weights, dtype=float)
            q = np.asarray(frames.q_amu12_ang, dtype=float)[:, 0]
            sigma = float(d.spread_amu12_ang)
            per_frame = [{"q_amu12_ang": float(x), "node_sigma":
                          float(x) / sigma if sigma > 0.0 else 0.0}
                         for x in q]
            mode = d.mode
            st = d.state
            level = (st.chain.steps[0] if st is not None
                     and len(st.chain.steps) == 1
                     and st.chain.start.name in ("ground", "level") else None)
            stated.update({
                "assumptions": assumptions_of_a_mode(d.words),
                "sampling_rule": (_RULE_GAUSS_HERMITE
                                  if isinstance(d.distribution.base, Gaussian)
                                  else _RULE_GAUSS),
                "sampling_nodes": rule_nodes(int(frames.exact_to_degree)),
                "quantum": (None if st is None
                            else 0 if st.is_classical else 1),
                "mode_index_1based": int(mode.index_1based),
                "frequency_cm1": float(mode.frequency_cm1),
                "result_frequency_cm1": (
                    None if mode.result_frequency_cm1 is None
                    else float(mode.result_frequency_cm1)),
                "zero_point_amplitude_amu12_ang": float(
                    mode.zero_point_amplitude_amu12_ang),
                "temperature_k": (None if d.temperature_k is None
                                  else float(d.temperature_k)),
                "quanta": (None if level is None
                           else int(level.get("quanta", 0))),
                "mean_quanta": (None if d.mean_quanta is None
                                else float(d.mean_quanta)),
                "spread_amu12_ang": sigma,
                "max_displacement_ang": d.outermost_move(
                    rule_nodes(int(frames.exact_to_degree)))})
        else:
            snaps = frames
            motion = snaps.motion
            if motion is None:
                raise FrameSetError(_GIVE_ITS_VIBRATION)
            v = motion.vibration
            positions = np.asarray(snaps.positions_ang, dtype=float)
            w = np.asarray(snaps.weights, dtype=float)
            per_frame = [{} for _ in positions]
            try:
                sampling = _sampling_of(snaps)
            except ValueError as exc:
                raise FrameSetError(
                    f"{exc} -- its set could not be read back with its "
                    f"motion") from exc
            included = [int(k) for k in snaps.mode_index_1based]
            every_real = sorted(included) == sorted(
                m.index_1based for m in v.modes if not m.has_imag)
            imaginary = [m.index_1based for m in v.modes if m.has_imag
                         and m.index_1based not in included]
            stated.update({
                "assumptions": _assumptions_of_snapshots(snaps, imaginary),
                "sampling_rule": _RULE_MONTE_CARLO,
                "samples": int(snaps.samples),
                "seed": int(snaps.seed),
                "start": int(snaps.start),
                # THE GENERATOR THAT DREW THE FRAMES: a set read back keeps
                # the row it was written with, never this process's numpy.
                "rng": ((snaps.rows.value("rng") if snaps.rows is not None
                         else None)
                        or f"numpy PCG64, SeedSequence([seed, mode, 0]), "
                           f"numpy {np.__version__}"),
                "antithetic": 1 if snaps.antithetic else 0,
                "modes": ("every real mode" if every_real
                          else ", ".join(str(k) for k in included)),
                "set_apart_modes": motion.set_apart_modes or None,
                "quantum": (None if not _keeps_background(motion)
                            or not motion.background_is_chain
                            else 0 if motion.classical else 1),
                "temperature_k": (float(motion.temperature_k)
                                  if _keeps_background(motion)
                                  and motion.temperature_k is not None
                                  else None)})
        person_rows: List[Dict[str, Any]] = []
        person_frames: List[List[Dict[str, Any]]] = [[] for _ in positions]
    else:
        if not isinstance(vibration, Vibration):
            raise FrameSetError(
                "a person's frames are written with the vibration they are "
                "of: write_frame_set(path, positions_ang, weights, "
                "vibration=v, ...)")
        if weights is None:
            raise FrameSetError("a person's frames are written with their "
                                "weights, one per frame")
        v = vibration
        given_positions = np.asarray(frames, dtype=float)
        if given_positions.ndim != 3 or given_positions.shape[1:] != (
                len(v.masses_amu), 3):
            raise FrameSetError(
                f"the frames are (frames, {len(v.masses_amu)}, 3) -- every "
                f"frame the vibration's {len(v.masses_amu)} atoms; got shape "
                f"{given_positions.shape}")
        # EACH WEIGHT A NUMBER BY THE ONE RULE (`units.finite_number`,
        # `model/datafiles.md` § 2c): a truth value or a text is no weight of 1 or 0.5,
        # NaN or an infinity none at all -- refused in the writer's words,
        # naming the weight, before anything is built.
        try:
            cells = np.asarray(weights, dtype=object).reshape(-1)
        except (TypeError, ValueError):
            cells = None
        if cells is None:
            raise FrameSetError(f"the weights given are no list of numbers: "
                                f"{_A_PERSONS_WEIGHTS}")
        read_w = [finite_number(cell) for cell in cells]
        unread = [k for k, w in enumerate(read_w) if w is None]
        if unread:
            # THE WEIGHT AS A REFUSAL QUOTES IT (`model/datafiles.md`
            # § 2c, `units.given_words`).
            cell = cells[unread[0]]
            raise FrameSetError(
                f"weight {unread[0] + 1} of those given is "
                f"{given_words(cell)}, no finite number: {_A_PERSONS_WEIGHTS}")
        given_w = np.array(read_w, dtype=float)
        if len(given_w) != len(given_positions):
            raise FrameSetError(
                f"{len(given_w)} weight(s) for {len(given_positions)} "
                f"frame(s): one weight per frame")
        person_frames = [list(r) for r in frame_rows] if frame_rows else [
            [] for _ in given_positions]
        if len(person_frames) != len(given_positions):
            raise FrameSetError(
                f"{len(person_frames)} frame row set(s) for "
                f"{len(given_positions)} frame(s): one set per frame")
        zero = list(frame0_rows or ())
        if not all(isinstance(r, dict) for r in [*rows, *zero]) or not all(
                isinstance(r, dict) for rs in person_frames for r in rs):
            raise FrameSetError(
                "a row is a mapping {name, value, unit?, note?} "
                "(model/structure.md 2.2d), in rows, in each frame's "
                "frame_rows and in frame0_rows")
        person_rows = [dict(r) for r in rows]
        own = _writers_own(v, given_positions)
        named = [n for n in own if n in
                 {r.get("name") for rs in [person_rows, *person_frames, zero]
                  for r in rs}]
        if named:
            raise FrameSetError(
                f"a row named {', '.join(named)} is the writer's own -- each "
                f"frame's weight is the weights given, its moves measured "
                f"from the coordinates, the provenance the vibration's: name "
                f"the row otherwise")
        # FRAME 0 AS THE PAIR HOLDS IT (§ 5; the user, 2026-11-24): a first
        # frame where the relaxed geometry stands, by the structure's one
        # rule of two places -- the rounding of a pair's six decimals --
        # IS frame 0, written exactly; one further off gets it prepended.
        relaxed = np.asarray(v.displaced({}), dtype=float)
        if farthest_apart(given_positions[0], relaxed)[1] <= SAME_PLACE_ANG:
            positions = np.concatenate([relaxed[None], given_positions[1:]])
            w = given_w
            if zero:
                # NO FRAME 0 IS PREPENDED, so the rows given for one have no
                # frame to land on: said, never dropped unsaid.
                said.append(
                    f"frame0_rows are not written: the first frame given is "
                    f"the relaxed geometry, frame 0 itself, so no frame 0 is "
                    f"prepended -- its rows are the first frame's, in "
                    f"frame_rows ({', '.join(str(r.get('name')) for r in zero)}"
                    f" given)")
        else:
            positions = np.concatenate([relaxed[None], given_positions])
            w = np.concatenate([[0.0], given_w])
            zero = [dict(r) for r in zero]
            absent = sorted({r["name"] for rs in person_frames for r in rs}
                            - {r.get("name") for r in zero})
            if absent:
                said.append(
                    f"the prepended frame 0 states no "
                    f"{', '.join(absent)}: the person's frames state "
                    f"{'it' if len(absent) == 1 else 'them'} and frame 0, "
                    f"the relaxed geometry, does not -- give its values in "
                    f"frame0_rows")
            person_frames = [zero] + person_frames
        if not any(r.get("name") == "assumptions" for r in person_rows):
            said.append(
                "the set states no assumptions row: what its average holds "
                "under is not said beside it -- give one, rows=[{\"name\": "
                "\"assumptions\", \"value\": ...}]")
        per_frame = [{} for _ in positions]

    if len(positions) < FEWEST_FRAMES:
        raise FrameSetError(
            f"{TWO_FRAMES_OR_MORE} (model/structure.md 2.2f): one frame is "
            f"the relaxed geometry alone -- the structure itself, which needs "
            f"no set")
    base = v.structure
    if base is None:
        raise FrameSetError("the vibration states no structure to write the "
                            "frames of")

    # EACH FRAME'S ROWS, IN THE VOCABULARY'S ORDER (§ 5.1): the measured
    # moves, the recipe's coordinate, the weight -- the person's own first.
    sets: List[List[Dict[str, Any]]] = []
    for f in range(len(positions)):
        values = {**_measured(positions, f), **per_frame[f],
                  WEIGHT_ROW: float(w[f])}
        sets.append(list(person_frames[f]) + [
            _row(r, values[r.name]) for r in ROWS
            if r.where == "frame" and r.name in values])
    try:
        built = base.with_frames(positions, frame_rows=sets)
    except ValueError as exc:
        raise FrameSetError(str(exc)) from exc
    # THE WEIGHTS' RULE (`model/structure.md` § 2.2f), every set's: a
    # recipe's meet it by construction, a person's are refused where they
    # break it -- the one rule's words (`frameset.read`).
    written = read(built)
    if written is None or written.weights is None:
        raise FrameSetError(
            f"{(written.warnings if written is not None else ('',))[0]}: "
            f"{_A_PERSONS_WEIGHTS}")

    # WHERE THE MODES CAME FROM, AND WHAT MADE THE FRAMES (§ 5, § 5.1), in
    # the vocabulary's order, after the person's own rows.
    stated.update(_provenance_of(v))
    try:
        for r in person_rows:
            built.set_customized(r.get("name"), r.get("value"),
                                 unit=r.get("unit"), note=r.get("note"))
        for r in ROWS:
            if r.where == "structure" and stated.get(r.name) is not None:
                built.set_customized(**_row(r, stated[r.name]))
    except ValueError as exc:
        raise FrameSetError(str(exc)) from exc
    built.set_channel(MASS_CHANNEL, AtomChannel(
        "value", {i: float(m) for i, m in enumerate(v.masses_amu)}))
    if sampling is not None:
        built.set_info("sampling", sampling)
    if state_record is not None:
        built.set_info("state", state_record)
    # ITS MODES AS COMBINATIONS (§ 5): where a set was turned or two
    # calculations aligned, each mode as its coefficients on the modes as
    # diagonalised, so a set read back binds to the motion it moved.
    combined = _combinations_of(v)
    if combined is not None:
        built.set_info("mode_coefficients", combined)

    # FRAME 0'S SETTINGS -- the record of the relaxation its geometry came
    # from, the one a transport citation takes its settings from (§ 1).
    if v.relaxation_calculation is not None:
        built.set_info("calculation", dict(v.relaxation_calculation))
    elif v.run is not None:
        if v.relaxation_said:
            said.append(v.relaxation_said)
    else:
        said.append(_no_run_said(v.read_path))

    # WHAT THE WRITER SAYS OF WHAT IT OWNS (§ 5): the held atoms where frame
    # 0 has them -- the weights refused above where they break their rule.
    held = [i for i in range(len(v.masses_amu))
            if i not in set(v.free_atom_idxs)]
    if held:
        moving = [f for f in range(1, len(positions))
                  if farthest_apart(positions[f][held],
                                    positions[0][held])[1] > SAME_PLACE_ANG]
        if moving:
            said.append(
                f"{', '.join(frame_words(f, len(positions)) for f in moving)} "
                f"{'moves' if len(moving) == 1 else 'move'} a held atom "
                f"({atom_words(held, v.element_symbols, limit=4)} held): "
                f"written as given")
    # WHAT A RECIPE'S STRAIGHT LINE DOES TO EACH BOND (§ 4.1): the sentence
    # where a straight-line stretch exceeds its bond's zero-point width, the
    # set written as asked; a person's frames carry no mode coordinate to
    # split by.
    if recipe and frames.bond_stretches is not None:
        said.extend(frames.bond_stretches.said)
    try:
        StructureCodec().write(built, out)
    except ValueError as exc:
        raise FrameSetError(str(exc)) from exc
    return Written(path=out, n_frames=int(len(positions)), said=tuple(said))


def _mode_of(v, mode):
    """Mode ``mode`` of the vibration ``v`` by its number -- a whole number
    -- or refused naming the modes there are (:class:`FrameSetError`)."""
    try:
        return v.mode(mode)
    except ValueError as exc:
        raise FrameSetError(str(exc)) from exc


def outermost_move_of(v, mode, chain_or_distribution, *,
                      nodes: Optional[int] = None) -> Optional[float]:
    """The outermost move of mode ``mode`` (its number) of the vibration
    ``v`` bound to ``chain_or_distribution`` (§ 4: `vibration.Mode.bind`,
    `ModeDistribution.outermost_move`, three nodes where ``nodes`` is
    unsaid) -- ``None`` for an imaginary mode, which has no state; a mode the
    vibration does not hold, or what binding refuses, refused by name
    (:class:`FrameSetError`).  The answer is a bare number, which cannot
    say which run it read: a vibration read from a folder that is not its
    run's own (one ``v.said`` names a run of -- a call's, its stage's, its
    calculation's, § 1) is refused by name, naming the run's folder to give
    (the user, 2026-12-02: "I don't like implicit operations")."""
    if v.said:
        # A FOLDER READ AS THE RUN IT NAMES: a number cannot say which.
        raise FrameSetError(
            f"{v.read_path} is not a run's own folder, and outermost_move "
            f"answers a number, which cannot say which run it read -- name "
            f"the run's folder, {v.run}, or its result file; "
            f"vibration(path).said says which run a folder names")
    m = _mode_of(v, mode)
    if m.has_imag:
        return None
    try:
        return m.bind(chain_or_distribution).outermost_move(
            DEFAULT_NODES if nodes is None else nodes)
    except ValueError as exc:
        raise FrameSetError(str(exc)) from exc


# ----------------------------------------------------------------------- #
#  The doors' set -- the command line's and the page's (§ 6)              #
# ----------------------------------------------------------------------- #

#: The doors' words for the state they ask (§ 2: asked every time).
_ASK_THE_STATE = (
    "the state the frames sample is asked every time, never assumed: a "
    "temperature (the thermal state), a mean number of quanta (the thermal "
    "state of that mean), or a number of quanta")

#: THE STATE'S ARGUMENTS, as the doors take them (§ 6) -- the page's ask
#: (`frameset_state`) and the write door's keys, the command line's flags
#: spelled as options (``--temperature``, ``--quanta``, …).
STATE_ASK_KEYS = ("temperature_k", "quanta", "mean_quanta")

#: EACH ARGUMENT IN THE DOORS' WORDS -- its noun (*a temperature* where two
#: are named at once, *the temperature* where its value is refused, unless
#: the caller names it otherwise: a page's box by its label) and what its
#: value may be, which the refusal of a value says after the name.
_ARGUMENT_WORDS = {
    "temperature_k": ("temperature",
                      "a number of kelvin, 0 or more -- the temperature the "
                      "frames sample, the junction's or a pumped mode's "
                      "effective one"),
    "mean_quanta": ("mean number of quanta", "0 or more"),
    "quanta": ("number of quanta", "a whole number, 0 or more")}


class StateRefused(FrameSetError):
    """The state the doors were asked names none they write -- named
    nowhere, two at once, a value that is none, an ask of another shape or
    with a key the doors do not take (§ 2, § 6) -- refused before any run is
    read: at the command line a usage error."""


def _offered(nodes) -> int:
    """``nodes`` when it is one of :data:`OFFERED_NODES` -- a whole number,
    an integer of any type and never ``3.0`` or a truth value
    (`units.whole_number`, the one rule of a count) -- refused by name
    otherwise (:class:`FrameSetError`)."""
    try:
        whole = whole_number(nodes, "the frame count", 1)
    except ValueError:
        whole = None
    if whole not in OFFERED_NODES:
        raise FrameSetError(
            f"the frame set is written at "
            f"{', '.join(str(n) for n in OFFERED_NODES[:-1])} or "
            f"{OFFERED_NODES[-1]} nodes, not {given_words(nodes)}")
    return whole


def doors_chain(*, temperature_k=None, quanta=None, mean_quanta=None,
                spell=None):
    """THE DOORS' CHOICE AS A CHAIN (§ 6: `frameset from-mode` and *Write
    frame set…* ask it every time) -- the one option given, made by the
    generic starts: a temperature ``states.thermal(temperature_k=T)``, a
    mean ``states.thermal(mean_quanta=n)``, a number of quanta
    ``states.level(n)``.  Asked before any run is read.  Refused by name
    (:class:`StateRefused`): none given, two at once, a value that is none
    -- a temperature in the doors' words; a value that is no number is the
    generic starts' to refuse (`units.finite_number`, the one rule of
    a number: a truth value or a text is none).  A refused value is named
    as ``spell`` names its argument -- a page's box by its label
    (`web/spectra.md` § 4.3) -- or, by default, by the doors' own noun for
    it (*the temperature*), as the command line and a script are told."""
    from .oscillator_state import level, thermal
    # EACH ARGUMENT BY ITS KEY, in the keys' one order (:data:`STATE_ASK_KEYS`).
    asked = {"temperature_k": temperature_k, "quanta": quanta,
             "mean_quanta": mean_quanta}
    named = {k: asked[k] for k in STATE_ASK_KEYS if asked[k] is not None}
    if not named:
        raise StateRefused(_ASK_THE_STATE)
    if len(named) > 1:
        raise StateRefused(
            f"{' and '.join('a ' + _ARGUMENT_WORDS[k][0] for k in named)} "
            f"name no one state -- {_ASK_THE_STATE}")
    (key, value), = named.items()
    try:
        if key == "temperature_k":
            return thermal(temperature_k=value)
        if key == "mean_quanta":
            return thermal(mean_quanta=value)
        return level(value)
    except ValueError:
        noun, may_be = _ARGUMENT_WORDS[key]
        raise StateRefused(
            f"{'the ' + noun if spell is None else spell(key)} is {may_be}; "
            f"{given_words(value)} is not one") from None


def read_state_ask(raw: Any, *, spell=None):
    """THE STATE A PAGE ASKS its readout at (`web/spectra.md` § 4.3, the
    load door's ``frameset_state``) -- ``{temperature_k?, quanta?,
    mean_quanta?}`` (:data:`STATE_ASK_KEYS`), made a chain by the doors'
    rule (:func:`doors_chain`).  Refused by name (:class:`StateRefused`):
    not that shape, a key it does not take -- with the key it is close to
    (`persist.unknown_keys`) -- or a choice the doors do not take, its value
    named as ``spell`` names the argument (the page: its box by its label),
    else in the doors' own words."""
    from .persist import unknown_keys
    if not isinstance(raw, dict):
        raise StateRefused(f"frameset_state is {{{', '.join(STATE_ASK_KEYS)}"
                           f"}}, the state's choice; got {given_words(raw)}")
    said = unknown_keys(raw, STATE_ASK_KEYS)
    if said:
        raise StateRefused(f"frameset_state: {said}")
    return doors_chain(**raw, spell=spell)


def _bound_of(m, chain):
    """Mode ``m`` bound to ``chain`` (`vibration.Mode.bind`), what binding
    refuses said as :class:`FrameSetError`."""
    try:
        return m.bind(chain)
    except ValueError as exc:
        raise FrameSetError(str(exc)) from exc


#: WHERE THE DOORS WARN THAT A MODE HOLDS MANY QUANTA, in eV -- the energy
#: its quanta put into it, ``<n> h c nu``: far up its ladder, where the
#: harmonic picture a set is drawn from may no longer hold (the user's
#: choice, 2026-11-24; science § 2a.2, § 7 item 1 -- a torsion can leave it
#: well below).  Said and, on the page, asked to confirm; never refused.
HARMONIC_LIMIT_EV = 1.0


def _beyond_harmonic(m, s) -> Optional[str]:
    """Words for mode ``m`` bound to a state ``s`` (a
    `vibration.ModeDistribution`) where its quanta put more than
    :data:`HARMONIC_LIMIT_EV` into it, else ``None``."""
    from .oscillator import _quanta_words
    if s.mean_quanta is None:
        return None
    energy = float(s.mean_quanta) * m.oscillator.quantum_ev
    if energy <= HARMONIC_LIMIT_EV:
        return None
    return (f"mode {m.index_1based} holds "
            f"{_quanta_words(s.mean_quanta, spec='.4g')} in this "
            f"state, {energy:.3g} eV -- more than {HARMONIC_LIMIT_EV:g} eV, "
            f"far up its ladder, where the harmonic picture the frames are "
            f"drawn from may no longer hold")


def _holds_words(mean_quanta: Optional[float],
                 spread_over_zero_point: float) -> str:
    """WHAT A STATE HOLDS, IN WORDS -- the one wording the command line and
    the page print (`web/spectra.md` § 4.3): its mean number of quanta, four
    figures, the noun the figure's (*1 quantum* for a mean of 1.0004), and
    its spread against its zero-point amplitude."""
    from .oscillator import _quanta_words
    held = ("" if mean_quanta is None else
            f"it holds {_quanta_words(mean_quanta, spec='.4g')} on average; ")
    return (f"{held}its spread is {spread_over_zero_point:.4g} times its "
            f"zero-point amplitude")


def readout(m, chain, node_counts=OFFERED_NODES) -> Optional[Dict[str, Any]]:
    """WHAT A STATE MEANS FOR MODE ``m`` BEFORE ITS SET IS WRITTEN
    (`web/spectra.md` § 4.3) -- the page's readout under the dialog, the
    load door's ``frameset`` block: ``{mean_quanta, spread_amu12_ang,
    spread_over_zero_point, outermost_move_ang: {"3": …, …},
    outermost_words: {"3": …, …}, straight_line_stretch: {"3": …, …},
    state, holds, beyond_harmonic}`` for the mode bound to ``chain``
    (:func:`doors_chain` makes it), ``state`` its words, ``holds`` its
    quanta and spread in words (:func:`_holds_words`), for each frame count
    of ``node_counts`` the outermost move, its sentence -- the frames' own
    (`vibration.Frames.outermost_words`), which the page shows as served --
    and the bond check's line (:func:`_straight_line_stretch`);
    ``beyond_harmonic`` the words where its quanta put
    more than :data:`HARMONIC_LIMIT_EV` into the mode, else ``None``.
    ``None`` for an imaginary mode, which has no state."""
    if m.has_imag:
        return None
    return _readout_of(m, _bound_of(m, chain), node_counts)


def _straight_line_stretch(frames, *, sentence: bool = True) -> Optional[str]:
    """THE BOND CHECK OF A MODE'S FRAMES IN ONE LINE (§ 4.1): the largest
    straight-line stretch against its bond's zero-point width -- with
    ``sentence``, the sentence where it exceeds the width
    (`vibration.BondStretches.line`), else the numbers alone
    (``.words``); ``None`` for a vibration that states no bonds, or none a
    mode can move."""
    bonds = frames.bond_stretches
    if bonds is None or not bonds.words:
        return None
    return bonds.line if sentence else bonds.words


def _readout_of(m, s, node_counts) -> Dict[str, Any]:
    """:func:`readout`'s block for mode ``m`` bound already (``s``), so the
    write door binds once."""
    q_zp = float(m.zero_point_amplitude_amu12_ang)
    spread = float(s.spread_amu12_ang)
    frames = {str(n): s.frames(n) for n in node_counts}
    return {
        "mean_quanta": None if s.mean_quanta is None else float(s.mean_quanta),
        "spread_amu12_ang": spread,
        "spread_over_zero_point": spread / q_zp,
        "outermost_move_ang": {str(n): s.outermost_move(n)
                               for n in node_counts},
        "outermost_words": {n: f.outermost_words for n, f in frames.items()},
        "straight_line_stretch": {n: _straight_line_stretch(f)
                                  for n, f in frames.items()},
        "state": s.words,
        "holds": _holds_words(s.mean_quanta, spread / q_zp),
        "beyond_harmonic": _beyond_harmonic(m, s)}


@dataclass(frozen=True)
class ModeFrames:
    """What a door's set wrote (:func:`frameset_from_mode`,
    :func:`frameset_from_result`): the pair's ``.xyz``
    (``path``), the mode's state in the set's words (``state``), its mean
    number of quanta and its spread against its zero-point amplitude
    (``spread_over_zero_point``), each frame's coordinate in units of the
    spread, largest atom move and weight (``frames``), the bond check's
    numbers (``straight_line_stretch``, § 4.1: the largest straight-line
    stretch against its bond's zero-point width; ``None`` for a vibration
    with no bond), and what was said (``said``): the writer's -- the bond
    check's sentence among it where a straight-line stretch exceeds its
    bond's width -- and where the quanta are many, the doors' warning
    (:data:`HARMONIC_LIMIT_EV`)."""
    path: Path
    state: str
    mean_quanta: float
    spread_over_zero_point: float
    frames: Tuple[Dict[str, float], ...]
    said: Tuple[str, ...]
    straight_line_stretch: Optional[str] = None

    @property
    def holds(self) -> str:
        """Its quanta and its spread in words (:func:`_holds_words`)."""
        return _holds_words(self.mean_quanta, self.spread_over_zero_point)

    @property
    def frame_lines(self) -> Tuple[str, ...]:
        """Each frame in words, named as every message names one
        (`structure.frame_words`): its coordinate in units of the spread,
        its largest atom move and its weight -- the one wording the command
        line and the page print."""
        from .structure import frame_words
        n = len(self.frames)
        return tuple(f"{frame_words(f, n)}: q/σ {row['q_sigma']:+.4f}, "
                     f"largest atom move {row['max_atom_displacement_ang']:.4f}"
                     f" Å, weight {row['weight']:.6f}"
                     for f, row in enumerate(self.frames))

    def to_wire(self, root) -> Dict[str, Any]:
        """As a page is answered: the pair's path from ``root`` (the tree)
        and as written (``written``, the folder a page announces), each
        frame and its line, what it holds, and what is said."""
        from .projects import address
        return {"path": address(self.path, root),
                "written": str(self.path),
                "frames": [dict(f) for f in self.frames],
                "lines": list(self.frame_lines), "holds": self.holds,
                "straight_line_stretch": self.straight_line_stretch,
                "said": list(self.said)}


def frameset_from_mode(run_folder, *, mode, out, chain,
                       nodes=DEFAULT_NODES) -> ModeFrames:
    """THE COMMAND LINE'S FRAME SET -- and the page's, of a result at its
    run's root (:func:`frameset_from_result`) -- (§ 6; the user's decision,
    `engines/vibration-record.md` § 9, item 2): the vibration run
    ``run_folder`` names -- its folder, or another of its calculation's, read
    as the run it names (:func:`vibration_of_run`, said) -- its mode ``mode``,
    counted as its result counts it, bound to ``chain``, the doors' choice made
    a chain (:func:`doors_chain`), its frames the ``nodes``-point rule of that
    state (one of :data:`OFFERED_NODES`, :data:`vibration.DEFAULT_NODES`
    unsaid), written as one pair at ``out`` (its ``.xyz``) by the one writer
    (:func:`write_frame_set`).

    Refused by name (:class:`FrameSetError`), the frame count, the chain and
    the pair's name before the run is read: another frame count, anything
    but a chain, a pair already at ``out``; then what the run door and the
    writer refuse, a mode the result does not hold, and what binding
    refuses -- an imaginary mode, in its words (`vibration.Mode.bind`) --
    each after the run door's resolution saying which run was read first
    (:meth:`NamedResult.refusals_name_the_run`)."""
    nodes = _asked_first(nodes, chain, out)
    named = _result_in_folder(run_folder, both_forms=False)
    return _mode_set_written(named, run_folder, mode=mode, out=out,
                             chain=chain, nodes=nodes)


def frameset_from_result(result, *, mode, out, chain,
                         nodes=DEFAULT_NODES) -> ModeFrames:
    """*WRITE FRAME SET…*'S SET (§ 1, § 6; `web/spectra.md` § 4.3): the
    vibration result the page shows, ``result``, read in its run
    (:func:`result_in_its_run`) -- at its run's root, through the run's
    folder, as :func:`frameset_from_mode` reads it, the set naming its run
    and its relaxation's record -- then written as
    :func:`frameset_from_mode` writes.  Its place read before anything is
    (:func:`_placed_in_its_run`), so the run is read once.  Refused by name
    (:class:`FrameSetError`): the frame count, the chain and the pair's
    name first, as there; a path that is no result file in its run, in
    :func:`result_in_its_run`'s words; then what :func:`frameset_from_mode`
    refuses."""
    from .sidecars.spectra import SpectraJsonError
    nodes = _asked_first(nodes, chain, out)
    try:
        _file, run = _placed_in_its_run(result)
    except SpectraJsonError as exc:
        raise FrameSetError(str(exc)) from exc
    return _mode_set_written(_result_in_folder(run, both_forms=False), run,
                             mode=mode, out=out, chain=chain, nodes=nodes)


def _asked_first(nodes, chain, out) -> int:
    """THE DOORS' ASK, READ BEFORE ANY RUN IS (§ 6): the frame count one of
    :data:`OFFERED_NODES` (answered), the state a chain (:func:`doors_chain`)
    and no pair already at ``out``."""
    from .oscillator_state import Chain
    nodes = _offered(nodes)
    if not isinstance(chain, Chain):
        raise FrameSetError(f"the doors' frame set is of a chain "
                            f"(doors_chain(...)); got {type(chain).__name__}")
    _checked_target(out)
    return nodes


def _mode_set_written(named: NamedResult, read_path, *, mode, out, chain,
                      nodes) -> ModeFrames:
    """THE DOORS' SET, WRITTEN (:func:`frameset_from_mode`,
    :func:`frameset_from_result`): the vibration of ``named``
    (:func:`_vibration_of_named`, ``read_path`` the path read), its mode
    ``mode`` bound to ``chain``, its ``nodes`` frames written at ``out`` by
    the one writer, each refusal saying which run was read first."""
    with named.refusals_name_the_run():
        v = _vibration_of_named(named, read_path)
        m = _mode_of(v, mode)
        s = _bound_of(m, chain)
        frames = s.frames(nodes)
        written = write_frame_set(out, frames)
    # WHAT IT WROTE, as the set states it -- each frame's coordinate in
    # units of the spread, largest move and weight, its rows -- and what the
    # state means, the readout's (one place each).
    from .frameset import read
    from .workingcopy_structure import StructureCodec
    rows = read(StructureCodec().load(written.path, frames=True))
    each = tuple({"q_sigma": float(rows.value("node_sigma", f)),
                  "max_atom_displacement_ang": float(
                      rows.value("max_atom_displacement_ang", f)),
                  "weight": float(w)}
                 for f, w in enumerate(rows.weights))
    said = _readout_of(m, s, (nodes,))
    return ModeFrames(
        path=written.path, state=s.words,
        mean_quanta=said["mean_quanta"],
        spread_over_zero_point=said["spread_over_zero_point"],
        frames=each,
        # WHICH RUN WAS READ first, where the folder named is not its own
        # (`Vibration.said`); then the doors' warning and the writer's.
        said=tuple(v.said)
        + ((said["beyond_harmonic"],) if said["beyond_harmonic"] else ())
        + tuple(written.said),
        # THE BOND CHECK'S NUMBERS, printed always; its sentence, where a
        # straight-line stretch exceeds its bond's width, is the writer's
        # note above (§ 4.1).
        straight_line_stretch=_straight_line_stretch(frames, sentence=False))


# ----------------------------------------------------------------------- #
#  The one reader                                                          #
# ----------------------------------------------------------------------- #

@dataclass(frozen=True, eq=False)
class FrameSet:
    """A frame set a person built, read back as written (§ 5): item ``i``
    frame ``i``; ``positions_ang`` (frames x atoms x 3), ``weights``
    (frames,), ``rows`` its rows as written (`frameset.FrameRows`); in the
    shape every set read back shares, ``q_amu12_ang`` (frames x 0) and
    ``mode_index_1based`` (0,) -- no mode's coordinate -- each frame's
    largest single-atom move from frame 0 and the mode moving it (0, none
    known), and ``said``."""
    positions_ang: Any
    weights: Any
    rows: Any
    said: Tuple[str, ...] = ()

    @property
    def q_amu12_ang(self):
        import numpy as np
        return np.zeros((len(self.weights), 0))

    @property
    def mode_index_1based(self):
        import numpy as np
        return np.zeros(0, dtype=int)

    @property
    def max_atom_displacement_ang(self):
        from .vibration import _largest_of_geometries
        return _largest_of_geometries(self.positions_ang, ())[0]

    @property
    def max_atom_mode_index_1based(self):
        from .vibration import _largest_of_geometries
        return _largest_of_geometries(self.positions_ang, ())[1]


def _mode_set_of(rows) -> Tuple[float, float]:
    """A MODE'S OWN SET'S MODE, AS ITS ROWS STATE IT -- the one reader
    :func:`weights_for_set` and :func:`read_frame_set` ask: the mode's
    ``frequency_cm1`` and ``zero_point_amplitude_amu12_ang``.  Refused by
    name (``ValueError``): a set stating neither."""
    nu = finite_number(rows.value("frequency_cm1"))
    q_zp = finite_number(rows.value("zero_point_amplitude_amu12_ang"))
    if nu is None or q_zp is None:
        raise ValueError(
            "the frames state no mode's frequency and zero-point amplitude "
            "(frequency_cm1, zero_point_amplitude_amu12_ang), which a mode's "
            "own set states: a state gives them no weights")
    return nu, q_zp


def _count_of(raw) -> Optional[int]:
    """A COUNT A SET'S ROW STATES -- the mode's number, its rule's nodes --
    as its writer writes one: a whole number of 1 or more, read by the one
    rule of a count (`units.whole_number`); ``None`` where the row states
    none or another (``2.5``, ``3.0``, a text) -- :func:`read_frame_set`
    then reads the set as a person's, as written, and says so."""
    try:
        return None if raw is None else whole_number(raw, "a count", 1)
    except ValueError:
        return None


def _bound_again(mode, record):
    """A RECORDED STATE BOUND AGAIN TO ITS MODE (§ 5): a chain's steps
    (`oscillator_state.Chain.from_record`) at the temperature its start
    took and from where, as recorded, or a distribution's family and
    numbers (`distribution.from_record`) -- the one way a set read back
    gets its state, for a mode's own set and each mode of a snapshot set."""
    from .distribution import from_record
    from .oscillator_state import Chain
    if "chain" in record:
        return mode._bound(Chain.from_record(record["chain"]),
                           record.get("temperature_k"),
                           record.get("temperature_from"))
    return mode._bound(from_record(record["distribution"]), None, None)


def _mode_at(v, number: int, frequency_cm1: float):
    """Mode ``number`` of ``v`` at the frequency a set states for it -- the
    unscaled one (the result's own, or at the vibration's masses), or
    another (a measured one) -- the one place a set's frequency is matched
    to its mode's.  Exactly: the set states the number its mode was at, and
    a row's number reads back as written -- but at other masses, where this
    process's diagonalisation may give the last bits otherwise, the mode's
    own wherever the two agree within the check on read's tolerance
    (:func:`_same_frequency`, § 5)."""
    mode = v.mode(number)
    if float(mode.frequency_cm1) == frequency_cm1:
        return mode
    if (v._free_masses_differ(v.result_masses_amu)
            and _same_frequency(v, mode.frequency_cm1, frequency_cm1)):
        # AT OTHER MASSES the mode's frequency is this machine's
        # diagonalisation's: the set's, where the two agree by the check on
        # read's one rule, is the mode's own, never one given beside it.
        return mode
    return mode.with_frequency(frequency_cm1)


def _same_frequency(v, a: float, b: float) -> bool:
    """Whether two of ``v``'s frequencies are one by the check on read's
    rule (`derived.eigenvalues_agree`, `engines/vibration.md` § 6.6): their
    eigenvalues within ``r`` of the largest of ``v``'s modes'."""
    import numpy as np
    from .spectra.derived import eigenvalues_agree
    from .spectra.normal_modes import eigenvalues_of
    largest = float(np.abs(eigenvalues_of(
        [m.frequency_cm1 for m in v.modes])).max())
    lam = eigenvalues_of([a, b])
    return eigenvalues_agree(lam[0], lam[1], largest)


def _at_masses(v, struct):
    """The vibration ``v`` at the masses a set's ``mass_amu`` channel holds
    (§ 5) -- `Vibration.with_masses` on every atom of the channel, each
    other one keeping its own, its modes kept where no free atom's mass
    changes -- so a set written at other masses binds to the modes it was
    written at; what `with_masses` refuses, an atom the vibration has not
    among them, its caller says."""
    channel = struct.get_channel(MASS_CHANNEL)
    if channel is None:
        return v
    return v.with_masses({int(i): float(m) for i, m in channel.data.items()})


def _combinations_of(v) -> Optional[List[List[Any]]]:
    """A VIBRATION'S MODES AS COMBINATIONS, as a set records them (§ 5):
    ``[[number, [[diagonalised number, coefficient], ...]], ...]``, each
    mode by its number and its coefficients on the modes as diagonalised
    that are not zero (`Vibration.mode_coefficients`); ``None`` where every
    mode is its own."""
    if v.combination is None:
        return None
    return [[m.index_1based, [[c + 1, float(x)] for c, x in enumerate(row)
                              if x != 0.0]]
            for m, row in zip(v.modes, v.mode_coefficients)]


def _as_recorded(v, struct):
    """The vibration ``v`` with its modes the combinations a set's
    ``info.mode_coefficients`` records (§ 5), each on ``v``'s modes as
    diagonalised (`Vibration._rebuilt`, the one door); where the set records
    none, ``v`` at its modes as diagonalised -- the modes such a set moved,
    whatever turn or alignment the ``v`` given holds."""
    import numpy as np
    combined = (struct.info or {}).get("mode_coefficients")
    if not combined:
        if v.combination is None:
            return v
        base = [m.index_1based for m in v.combination.modes]
        return v._rebuilt(base, np.eye(len(base)))
    n = len(v.modes)
    C = np.zeros((len(combined), n))
    for j, (_, row) in enumerate(combined):
        for c, x in row:
            C[j, int(c) - 1] = float(x)
    return v._rebuilt([int(number) for number, _ in combined], C)


def _at_scale(v, scale: float):
    """The vibration ``v`` at the frequency scale a set states (1 where it
    states none) -- set at that total from the unscaled frequencies, the
    result's own or at the vibration's masses
    (`vibration.Vibration._at_total`, the one place), never compounded on
    ``v``'s, so the frequencies are the very numbers the set was written
    at."""
    scale = float(scale)
    return v if float(v.frequency_scale) == scale else v._at_total(scale)


def _run_of_set(provenance) -> Optional[Path]:
    """The vibration run a set names (:func:`_provenance`'s ``run``, its
    ``vibration_run`` row), as a folder: its address read back through the projects tree
    (`projects.at`), or the full path it was written as where it lay
    outside the tree."""
    from .projects import OutsideRoot, at
    named = (provenance or {}).get("run")
    if not named:
        return None
    try:
        return at(str(named))
    except OutsideRoot:
        return Path(str(named))


#: THE RULES the toolkit's mode sets are written by -- a set stating one of
#: them, with its nodes, is the toolkit's own (§ 4, § 5.1).
_MODE_RULES = (_RULE_GAUSS_HERMITE, _RULE_GAUSS)


def read_frame_set(path, *, vibration=None):
    """A FRAME SET READ BACK AS WRITTEN (§ 5) -- every frame, frame 0
    included, item ``i`` frame ``i``, and its rows as written (``rows``, the
    structure's own reader's `frameset.FrameRows`, on whichever kind it
    is, what :func:`weights_for_set` takes): a `vibration.Snapshots` for the
    toolkit's snapshot set (its ``info.sampling``, each mode's recorded
    state bound again), a `vibration.Frames` for the toolkit's own mode set
    (its ``sampling_rule`` a mode's rule with its ``sampling_nodes``, every
    frame's coordinate stated; its ``info.state`` bound again to its mode,
    of its vibration -- a set that records none, a person's frames in the
    rule's rows, read without its state, said once, its run not reopened),
    or a :class:`FrameSet` for any other -- a person's set built otherwise,
    said where it names a recipe's rows.  The vibration is the one given,
    or the run the set names reopened (:func:`vibration_of_run`), brought to the set's masses
    -- `Vibration.with_masses` on every atom of its ``mass_amu`` channel
    (§ 5) -- its modes made the combinations the set records
    (``info.mode_coefficients``), then to its frequency scale; where neither
    is had, the run's result is not the one the set names, or
    ``with_masses`` refuses (an atom it has not), the
    set is read without it -- its geometries, weights, moves and analyses
    whole -- and said; a recorded state or motion that does not bind again
    is said, the set read without it.  A set's geometries are the file's:
    its frames made again where its state or motion binds -- a snapshot
    set's on its vibration's modes, a mode's own set's on its mode -- and
    standing apart from the file's beyond `structure.SAME_PLACE_ANG` are
    said, never put in their place.

    Refused by name (:class:`FrameSetError`): a pair that does not read,
    one structure, a set whose weights break the rule -- a frame stating
    none, one that is no number, a sum off 1 (`frameset.weights_of`,
    `model/structure.md` § 2.2f) -- a vibration given that is no vibration
    or not the set's (its result's sha256 not the set's).  A snapshot set
    written by 2.82-2.84 -- its motion recorded the old way, no
    ``background`` -- is read as a person's set, said
    (`execution/job-contracts.md` § 6.1b)."""
    import numpy as np
    from .distribution import rule_degree
    from .frameset import FrameWeightsError, read, weights_of
    from .sidecars.molstruct import is_geometry, is_sidecar
    from .vibration import Frames, Snapshots, Vibration
    from .workingcopy_structure import StructureCodec
    name = Path(os.fspath(path)).name
    if is_sidecar(path):
        # A PAIR IS NAMED BY ITS .xyz, its sidecar beside it read with it.
        raise FrameSetError(
            f"{name} is a pair's sidecar: a frame set is read from its .xyz, "
            f"{StructureCodec.named(path).name}")
    folder = Path(os.fspath(path)).is_dir()
    if folder or not is_geometry(path):
        # A FOLDER, OR A FILE NO STRUCTURE READER OPENS -- a run's folder, its
        # result: no frame set, in the toolkit's words.
        raise FrameSetError(
            f"{name} is {'a folder' if folder else 'no structure file'}: a "
            f"frame set is read from its pair's .xyz, the .molstruct.json "
            f"beside it")
    try:
        struct = StructureCodec().load(path, frames=True, said_out=[])
    except (ValueError, OSError) as exc:
        raise FrameSetError(f"{name}: {exc}") from exc
    if struct.frames is None or struct.n_frames < FEWEST_FRAMES:
        raise FrameSetError(f"{name} holds one structure: "
                            f"{TWO_FRAMES_OR_MORE}")
    # EVERY FRAME'S WEIGHT, THEIR SUM 1 (`model/structure.md` § 2.2f): a set
    # that breaks the rule is refused, its frames named, the way on said.
    try:
        weights = np.asarray(weights_of(struct), dtype=float)
    except FrameWeightsError as exc:
        raise FrameSetError(f"{name}: {exc}") from exc
    rows = read(struct)
    positions = np.asarray(struct.frames, dtype=float)
    said: List[str] = []
    provenance = _provenance(rows)
    stated_sha = (provenance or {}).get("result_sha256")
    v = vibration
    if v is not None:
        if not isinstance(v, Vibration):
            raise FrameSetError(f"vibration is a vibration "
                                f"(postprocess.vibration(...)), not a "
                                f"{type(v).__name__}")
        if stated_sha and v.result_sha256 and v.result_sha256 != stated_sha:
            raise FrameSetError(
                f"the vibration given is not {name}'s: its result's sha256 "
                f"is {v.result_sha256[:12]}…, the set's "
                f"{str(stated_sha)[:12]}… -- give the vibration it was "
                f"written from, or none")

    # WHAT THE SET IS: the toolkit's own by what the toolkit writes.
    sampling = (struct.info or {}).get("sampling")
    kind = _kind_of(rows)
    # THE MODE'S NUMBER, a whole number of 1 or more, as its writer wrote it
    # -- an integer, never 2.5 nor 3.0 (`units.whole_number`, the one rule of
    # a count); anything else is a person's row, read as a person's set.
    number = _count_of(rows.value("mode_index_1based"))
    n = struct.n_frames
    q_rows = [finite_number(rows.value("q_amu12_ang", f)) for f in range(n)]
    if kind == _SNAPSHOT_SET and not isinstance(sampling, dict):
        said.append("the set states a snapshot set's rows but no "
                    "info.sampling, which the toolkit writes: it is read as "
                    "a person's set")
        kind = None
    if kind == _SNAPSHOT_SET and "background" not in sampling:
        # A SNAPSHOT SET 2.82-2.84 WROTE records its motion the old way: its
        # frames and weights mean what they meant, its motion's record is
        # not read -- said as every note of an older file is
        # (`persist.said`, `execution/job-contracts.md` § 6.1b).
        from .persist import file_label, said as say
        say(f"{file_label(path)} is a snapshot set written by molbuilder "
            f"2.82-2.84, "
            f"which records its motion the old way: its frames and weights "
            f"are read, its motion's record (info.sampling) is not -- read "
            f"as a person's set")
        kind = None
    if kind == _MODE_SET:
        try:
            nu, _q_zp = _mode_set_of(rows)
        except ValueError:
            nu = None
        # THE RULE'S NODES, a whole number of 1 or more, as its writer
        # wrote it (`distribution.rule_degree` takes no other).
        nodes = _count_of(rows.value("sampling_nodes"))
        if (nu is None or number is None or nodes is None
                or rows.value("sampling_rule") not in _MODE_RULES
                or any(x is None for x in q_rows)):
            said.append("the set states a mode's rows but not as the "
                        "toolkit writes its own -- its rule, nodes, mode and "
                        "every frame's coordinate: it is read as a person's "
                        "set, as written")
            kind = None
    if kind is None:
        return FrameSet(positions, weights, rows, tuple(said))

    # A MODE'S SET THAT RECORDS NO STATE (a person's frames in the rule's
    # rows) is read without it, whatever vibration is had: its run is not
    # reopened, and no vibration is asked for, which could bind nothing.
    record = (struct.info or {}).get("state")
    stateless = kind == _MODE_SET and not isinstance(record, dict)
    if v is None and not stateless:
        run = _run_of_set(provenance)
        if run is None:
            said.append("the set names no vibration run: it is read without "
                        "its vibration -- give one, read_frame_set(path, "
                        "vibration=v)")
        else:
            try:
                v = vibration_of_run(run)
            except FrameSetError as exc:
                said.append(f"its vibration run does not read now ({exc}): "
                            f"the set is read without it -- give one, "
                            f"read_frame_set(path, vibration=v)")
            if v is not None and stated_sha and v.result_sha256 != stated_sha:
                said.append("its vibration run's result is not the one the "
                            "set was written from (its sha256 differs): the "
                            "set is read without it -- give the vibration it "
                            "was written from, read_frame_set(path, "
                            "vibration=v)")
                v = None

    # THE SET'S VIBRATION (§ 5): brought to the set's masses first -- its
    # mass channel's, through `with_masses` -- then its modes made the
    # combinations the set records (a set turned, two calculations aligned;
    # none, the modes as diagonalised), then to its frequency scale below.
    if v is not None:
        try:
            v = _as_recorded(_at_masses(v, struct), struct)
        except ValueError as exc:
            said.append(f"its vibration is not brought to the set's masses "
                        f"({exc}): it is read without its vibration")
            v = None

    if kind == _MODE_SET:
        q = np.array([[x] for x in q_rows], dtype=float)
        bound = None
        if stateless:
            said.append("the set records no state (info.state): its frames, "
                        "weights, coordinates and moves are read whole, its "
                        "state is not")
        elif v is not None:
            scale = finite_number(rows.value("frequency_scale")) or 1.0
            mode = _mode_at(_at_scale(v, scale), int(number), nu)
            try:
                bound = _bound_again(mode, record)
            except ValueError as exc:
                said.append(f"its recorded state does not bind again ({exc}): "
                            f"it is read without its state")
            if bound is not None:
                said.extend(_made_again_apart(mode.vibration, [int(number)],
                                              q, positions))
        return Frames(q, weights, rule_degree(nodes), mode_distribution=bound,
                      positions_ang=positions, read_said=tuple(said),
                      read_mode=int(number), rows=rows)

    modes = np.array(sampling.get("modes") or [], dtype=int)
    q = np.asarray(sampling.get("q_amu12_ang") or [], dtype=float).reshape(
        n, len(modes))
    motion = None
    if v is not None:
        try:
            motion = _motion_of(v, sampling)
        except ValueError as exc:
            said.append(f"its recorded motion does not bind again ({exc}): "
                        f"it is read without its motion")
    if motion is not None:
        said.extend(_made_again_apart(motion.vibration, modes, q, positions))
    return Snapshots(motion, modes, q, bool(sampling.get("antithetic")),
                     int(rows.value("seed")), int(rows.value("start")),
                     written_positions_ang=positions, read_said=tuple(said),
                     written_weights=weights, rows=rows)


def _made_again_apart(v, modes, q, positions) -> List[str]:
    """A SET'S FRAMES MADE AGAIN against the file's (§ 5) -- a snapshot
    set's on its motion's modes, a mode's own set's on its mode: each
    frame's coordinates ``q`` along the modes ``modes`` of ``v`` -- the
    relaxed geometry and ``sum_k Q_k L_k``, the vibration's one rule --
    compared with the geometries the file holds, ``positions``, by the one
    measure (`structure.farthest_apart`); the one sentence where the
    farthest stands beyond the pair's `structure.SAME_PLACE_ANG`, ``[]``
    else.  The file's are kept either way."""
    import numpy as np
    from .structure import (SAME_PLACE_ANG, atom_words, farthest_apart,
                            frame_words)
    made = v.positions_ang[None] + v._moves(modes, q)
    apart = [farthest_apart(a, b) for a, b in zip(made, positions)]
    f = int(np.argmax([d for _i, d in apart]))
    i, d = apart[f]
    if d <= SAME_PLACE_ANG:
        return []
    return [f"its frames made again on its vibration's modes stand up to "
            f"{d:.2g} Å from the file's ({frame_words(f, len(positions))}, "
            f"{atom_words(i, v.element_symbols)}) -- as where the modes it "
            f"was written on point otherwise than these (a degenerate set "
            f"turned, a mode stated the other way) or a frame was edited: "
            f"the set's geometries are the file's, its moves and bond check "
            f"its vibration's modes'"]


def _motion_of(v, sampling):
    """The motion a snapshot set's ``info.sampling`` records, rebuilt whole
    on its vibration ``v`` at the set's frequency scale -- its background,
    each mode's recorded state bound again (:func:`_bound_again`), the
    motion's notes -- so a set read back draws and says as the one
    written."""
    from .distribution import from_record
    from .oscillator_state import Chain
    from .vibration import Motion
    v = _at_scale(v, sampling.get("frequency_scale") or 1.0)
    b = sampling["background"]
    background = (Chain.from_record(b["chain"]) if "chain" in b
                  else from_record(b["distribution"]))
    distributions = {
        int(k): _bound_again(_mode_at(v, int(k), float(s["frequency_cm1"])), s)
        for k, s in (sampling.get("states") or {}).items()}
    return Motion(v, distributions, background, b.get("temperature_k"),
                  b.get("temperature_from"),
                  tuple(str(n) for n in sampling.get("notes") or ()),
                  tuple(int(k) for k in sampling.get("set_apart") or ()),
                  tuple(int(k) for k in sampling.get("left_out") or ()),
                  tuple(str(s) for s in sampling.get("mode_selection") or ()))


# ----------------------------------------------------------------------- #
#  Where a set came from                                                    #
# ----------------------------------------------------------------------- #

def _provenance(rows) -> Optional[Dict[str, Any]]:
    """Where a vibration's set came from, for :func:`read_frame_set` to read
    its vibration again: ``{run, result_sha256}`` from its two provenance
    rows -- ``None`` where it states neither."""
    if any(rows.value(n) is not None
           for n in ("vibration_run", "vibration_result_sha256")):
        return {"run": rows.value("vibration_run"),
                "result_sha256": rows.value("vibration_result_sha256")}
    return None


# ----------------------------------------------------------------------- #
#  The weights for a set's rows at a state                                 #
# ----------------------------------------------------------------------- #

def weights_for_set(rows, chain_or_distribution):
    """THE WEIGHTS OF A SET'S ROWS FOR A STATE (§ 7): ``rows`` the frame
    set's rows (`frameset.FrameRows`, as `postprocess.frame_rows` reads them
    from a calculation's data file, or a set read back carries them,
    :func:`read_frame_set`'s ``rows``); ``chain_or_distribution`` placed on the
    oscillator of the set's mode, at its ``frequency_cm1`` and in its
    ``zero_point_amplitude_amu12_ang`` (`vibration._placed`, § 2's binding
    without the molecule: the rows state the mode), an open start taking
    the set's own ``temperature_k`` row; each frame's coordinate
    ``q_amu12_ang`` read from the rows, frame 0's included -- the weights
    and their words by `vibration.weights_of_frames`, given the set's
    written weights, a `distribution.PointWeights`.  Said first, where the
    set decides it: the set's temperature taken, named.  Each row it reads
    is taken in the unit its name carries (`model/structure.md` § 2.2d: a
    row is made so).

    Refused by name (``ValueError``): what is no frame set's rows; no rows
    -- one structure; rows whose weights break the rule (`frameset.read`'s
    words, `model/structure.md` § 2.2f); a snapshot set -- its frames have no single mode's coordinate and its
    weights are equal: another motion is another set (science § 5.5); a
    set stating no mode's frequency and zero-point amplitude, or a frame
    stating no coordinate; an open start, of a set that states no
    temperature; and what binding and ``weights_of_frames`` refuse."""
    from .frameset import FrameRows
    from .oscillator import Oscillator
    from .structure import frame_words
    from .vibration import THE_SETS, _bound_words, _placed, weights_of_frames
    if rows is not None and not isinstance(rows, FrameRows):
        raise ValueError(
            f"the weights are for a frame set's rows -- "
            f"postprocess.frame_rows(data_file) for a transport "
            f"calculation's, read_frame_set(path).rows for a set read back "
            f"-- not a {type(rows).__name__}")
    if rows is None or len(rows.frames) < FEWEST_FRAMES:
        raise ValueError("no frame set's rows -- one structure: there is no "
                         "mode's coordinate to weight it by")
    if rows.weights is None:
        # THE SET'S OWN WEIGHTS, the ones its frames were written with: a set
        # whose weights break the rule has none to re-weight from.
        raise ValueError(f"{rows.warnings[0]}: every frame's weight is "
                         f"required, their sum 1 (model/structure.md 2.2f) "
                         f"-- the set's own weights are what its frames are "
                         f"re-weighted from")
    if _kind_of(rows) == _SNAPSHOT_SET:
        raise ValueError(
            "a snapshot set is not re-weighted for another motion: its "
            "frames have no single mode's coordinate and its weights are "
            "equal -- the weights another distribution would need are "
            "likelihood ratios, the frames needed growing by their mean "
            "square (science/vibrational-averaging.md 5.5); another motion "
            "is another set")
    nu, q_zp = _mode_set_of(rows)
    n = len(rows.frames)
    q = [finite_number(rows.value("q_amu12_ang", f)) for f in range(n)]
    missing = [frame_words(f, n) for f, v in enumerate(q) if v is None]
    if missing:
        raise ValueError(
            f"{', '.join(missing)} {'states' if len(missing) == 1 else 'state'}"
            f" no position along the mode (q_amu12_ang): every frame's "
            f"coordinate is what its weight is computed from")
    stated = finite_number(rows.value("temperature_k"))
    _chain, state, given, d, t, source = _placed(
        Oscillator(nu), q_zp, chain_or_distribution, stated, THE_SETS)
    weights = weights_of_frames(d, q, rows.weights)
    if source != THE_SETS:
        return weights
    return replace(weights, said=(
        f"the set's temperature, {t:g} K (its temperature_k row), taken for "
        f"{_bound_words(state, given, None)}", *weights.said))


__all__ = ["FrameSetError", "TWO_FORMS", "IN_NO_RUN", "vibration_of",
           "result_file_of", "result_in_its_run",
           "NamedResult", "SeveralResultsRefused", "no_result_words",
           "pyscf_no_result_words",
           "MASS_CHANNEL", "ROWS", "Row",
           "assumptions_of_a_mode",
           "vibration_of_run",
           "weights_for_set", "write_frame_set", "Written", "read_frame_set",
           "FrameSet", "outermost_move_of",
           "STATE_ASK_KEYS", "StateRefused", "doors_chain",
           "read_state_ask", "readout", "HARMONIC_LIMIT_EV", "ModeFrames",
           "frameset_from_mode", "frameset_from_result"]
