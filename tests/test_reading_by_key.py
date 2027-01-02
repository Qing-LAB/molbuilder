"""EVERY FILE READ BY KEY, ITS VERSION A NOTE -- `execution/job-contracts.md`
§ 6.1b (*every access judged key by key, never by a version number*) and
`model/structure-molstruct.md` § 2-3 (every pair version read).

Each row is a file as a person meets it: a current one its writer wrote on
the road -- a calculation `molbuilder describe` writes and `jobset prep`
prepares, this machine's record, a structure pair the road saves, the
carried CO2 vibration (`engines/vibration-frames.md` § 6.1) and what its
export writes -- then given the version, or the keys, an older or a later
release wrote it with (`archive/audits/2026-12-11-version-audit/`, which
says what each version held), and met at a door a person uses: one that
reads -- the command line's `status` and `machines`, Task setup's folder, a
script's readers -- or one that acts: `prep`, `launch`, `describe`.

What a row checks, by the contract -- each older file built as the release
it names wrote it (its version, the keys it held, its writer stated or not),
never a shape no release wrote:

- an older file READ, its version said beside what was read;
- a row of the keys whose meaning changed APPLIED -- the value as read, and
  its words;
- a key the reader does not know SAID reading, and REFUSED acting;
- a key added since, SAID MISSING in an older file, and REFUSED in a file
  from that version on;
- THE FLOOR: a result or data file written before its own layout took
  its present form (the data files, molbuilder 2.72.3; the vibration
  result, version 9; the Raman view, version 5) refused, with its way on;
- a LATER version read reading, and refused acting;
- a key a release RENAMED read under its name now, said; one it RETIRED
  said with the value it held, not read -- and, where that value decided
  the run, refused acting (the item history, `data/item_history.toml`);
- a key an older file LEFT OUT read as what its absence meant, said.

A note reaches a person where they read (§ 6.1b, *For developers*): on the
command line as ``note: <words>`` after its answer; on a page in the
answer's ``X-Molbuilder-Said``, a JSON list; in a script or a notebook as a
`persist.ReadNote` warning.

THE SILENT FAILURES: a calculation whose files mean what they meant refused
whole for the number they state (2.87.0 to 2.107.0); a value read in its old
meaning as if it held today's -- a cutoff in Ry read as eV, a 0 broadening
as none; a key the reader does not know dropped unsaid; a later molbuilder's
file acted on past keys this one cannot vouch for.
"""
from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

from support.node_esm import LIB
from support.road import (described, jobset, prep_groups, road_tree,
                          said_of, served, typed_here)

#: THE RYDBERG ENERGY IN eV (CODATA 2018): an older template's optical
#: values, written in Ry, as this molbuilder reads them (§ 6.1b's row).
RY_EV = 13.605693122994

#: A LATER MOLBUILDER'S FILE: what a reader says of it (§ 6.1b, *Reading*)
#: and the words an acting verb refuses it in, its way on the molbuilder
#: that wrote it (§ 6.1b, *Acting*).
_LATER_READ = ("written by a later molbuilder",
               "the keys this molbuilder does not know are not read")
_LATER = ("written by a later molbuilder than this one",
          "open it with the molbuilder that wrote it")


# --------------------------------------------------------------------- #
#  What a person meets at a door                                         #
# --------------------------------------------------------------------- #

@dataclass
class Met:
    """What a door answered: its refusal's words (``""`` when it read), the
    notes it said beside its answer, what it read, and all it printed."""
    refused: str = ""
    notes: List[str] = field(default_factory=list)
    answer: Any = None
    said: str = ""

    def noted(self) -> str:
        return " | ".join(" ".join(n.split()) for n in self.notes)


def _typed(capsys, *words) -> Met:
    """`molbuilder <words>` as a person types it (`support.road.typed_here`):
    a refusal is its ``Error:`` line and exit 1; its notes the ``note:``
    lines it prints after its answer."""
    got = typed_here(capsys, *words)
    refused = ""
    if got.code != 0:
        refused = " ".join(" ".join(
            ln for ln in got.err.splitlines()
            if not ln.startswith("note: ")).split()) or got.said
    return Met(refused=refused, notes=got.notes, answer=got.out,
               said=got.said)


def _asked(route: str, **query) -> Met:
    """A route a page asks: a refusal its ``error`` (a 4xx), its notes the
    answer's ``X-Molbuilder-Said``, a JSON list."""
    got = served().get(route, query_string=query)
    body = got.get_json()
    notes = said_of(got)
    refused = (str(body.get("error") or "")
               if got.status_code >= 400 and isinstance(body, dict) else "")
    return Met(refused=refused, notes=notes, answer=body,
               said=json.dumps(body))


def _scripted(read: Callable[[], Any]) -> Met:
    """A script's reader (`molbuilder.postprocess`, a module's door): a
    refusal is what it raised, its notes the `ReadNote` warnings it
    gave, as a notebook shows them under its cell."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            got, refused = read(), ""
        except Exception as exc:                        # noqa: BLE001
            got, refused = None, f"{type(exc).__name__}: {exc}"
    notes = [str(w.message) for w in caught
             if w.category.__name__ == "ReadNote"]
    return Met(refused=" ".join(refused.split()), notes=notes, answer=got)


# --------------------------------------------------------------------- #
#  The files, as the road writes them                                    #
# --------------------------------------------------------------------- #

@dataclass
class Case:
    """The files a row starts from: the calculation, and the file the row
    gives an older or a later release's shape."""
    calc: Path
    file: Path
    tree: Path


def _h2(tmp_path, monkeypatch) -> Case:
    """The road's H2 optimization, described."""
    tree = road_tree(tmp_path, monkeypatch)
    calc = described(tree)
    return Case(calc=calc, file=calc / "task.json", tree=tree)


def _h2_pyscf_vibration(tmp_path, monkeypatch) -> Case:
    """The road's H2 described as a PySCF vibration: its template."""
    tree = road_tree(tmp_path, monkeypatch, engine="pyscf")
    calc = described(tree, calculation="vibration", engine="pyscf")
    return Case(calc=calc, file=calc / "H2.template.toml", tree=tree)


def _h2_prepared(tmp_path, monkeypatch) -> Case:
    """The road's H2, its first group prepared."""
    case = _h2(tmp_path, monkeypatch)
    prep_groups(case.calc, 1)
    return case


def _co2(tmp_path, monkeypatch) -> Case:
    """The carried CO2 vibration, SIESTA's: its template's optical values,
    its result, its data files."""
    from conftest import point_the_one_door_at
    from support.real_runs import carried
    tree = point_the_one_door_at(tmp_path, monkeypatch.setenv)
    calc = carried(tree, "CO2")
    return Case(calc=calc, file=calc / "CO2.template.toml", tree=tree)


def _co2_described(tmp_path, monkeypatch) -> Case:
    """The road's CO2 described as a SIESTA vibration: its template."""
    from support.road import CO2
    tree = road_tree(tmp_path, monkeypatch, structure=CO2)
    calc = described(tree, calculation="vibration", name="CO2")
    return Case(calc=calc, file=calc / "CO2.template.toml", tree=tree)


def _water_2_6_0(tmp_path, monkeypatch) -> Case:
    """A SIESTA optimization of water as molbuilder 2.6.0's own `jobset
    init` described it (`tests/data/older/calc_2_6_0/`), on the road."""
    import shutil
    tree = road_tree(tmp_path, monkeypatch)
    calc = tree / "opt" / "H2O-opt"
    shutil.copytree(_OLDER / "calc_2_6_0" / "H2O-opt", calc)
    return Case(calc=calc, file=calc / "task.json", tree=tree)


def _co2_run_with_its_deck(tmp_path, monkeypatch) -> Case:
    """The road's CO2 described as a PySCF vibration, its first group
    prepared -- its run's deck written -- and the carried CO2 run's result
    laid in that run, where a finished run leaves its result."""
    import shutil
    from molbuilder import data_dir
    from molbuilder.runfiles import ROLE_SPECTRA, compose
    from molbuilder.runs import run_of
    from support.road import CO2
    tree = road_tree(tmp_path, monkeypatch, structure=CO2, engine="pyscf")
    case = Case(calc=described(tree, calculation="vibration",
                               engine="pyscf", name="CO2"),
                file=Path(), tree=tree)
    prep_groups(case.calc, 1)
    run = case.calc / "01_freq" / "run-0"
    result = run / compose(run_of(run).label, ROLE_SPECTRA)
    shutil.copy(data_dir() / "examples" / "vibration-frames-run" / "CO2"
                / "01_freq" / "run-0" / "CO2.spectra.json", result)
    return Case(calc=case.calc, file=result, tree=case.tree)


def _transport(tmp_path, monkeypatch) -> Case:
    """A transport calculation on the road, its first group prepared: its
    junction composed and the composition recorded beside `task.json`."""
    from support.junction import bridged_chain
    junction = {**bridged_chain(), "info": {"calculation": {"contract": {}}}}
    tree = road_tree(tmp_path, monkeypatch, structure=junction)
    calc = described(tree, calculation="transport", name="T")
    prep_groups(calc, 1)
    return Case(calc=calc, file=calc / "slot-provenance.json", tree=tree)


def _transport_described(tmp_path, monkeypatch) -> Case:
    """The road's transport calculation, described: its template."""
    from support.junction import bridged_chain
    junction = {**bridged_chain(), "info": {"calculation": {"contract": {}}}}
    tree = road_tree(tmp_path, monkeypatch, structure=junction)
    calc = described(tree, calculation="transport", name="T")
    return Case(calc=calc, file=calc / "T.template.toml", tree=tree)


def _json_edit(path: Path, edit: Callable[[dict], None]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    edit(d)
    path.write_text(json.dumps(d, indent=2), encoding="utf-8")


def _toml_set(path: Path, item: Optional[str], key: str, value: str) -> None:
    """``key = value`` (TOML text) set at the top of ``path``, or in its
    ``[item.<item>]`` table -- the rest of the file as its writer wrote
    it."""
    text = path.read_text(encoding="utf-8")
    if item is None:
        head, sep, rest = text.partition("\n[")
        lines = [ln for ln in head.splitlines()
                 if not re.match(rf"{re.escape(key)}\s*=", ln)]
        text = "\n".join(lines + [f"{key} = {value}"]) + sep + rest
    else:
        header = f"[item.{item}]\n"
        at = text.index(header) + len(header)
        end = text.find("\n[", at)
        end = len(text) if end < 0 else end + 1
        body = [ln for ln in text[at:end].splitlines()
                if ln and not re.match(rf"{re.escape(key)}\s*=", ln)]
        text = (text[:at] + "\n".join(body + [f"{key} = {value}"]) + "\n"
                + ("\n" if end < len(text) else "") + text[end:].lstrip("\n"))
    path.write_text(text, encoding="utf-8")


def _h2_bench(tmp_path, monkeypatch) -> Case:
    """The road's H2, its `coarse` benchmark prepared and summarized: the
    benchmark result `jobset summarize bench` writes."""
    from support.road import declare_bench
    case = _h2(tmp_path, monkeypatch)
    declare_bench(case.calc, {"mpi_np": [2], "omp_threads": [1]})
    for words in (("prep", "bench", "coarse", "--target", "this"),
                  ("summarize", "bench", "coarse")):
        r = jobset(*words, "--bundle", case.calc)
        assert r.exit_code == 0, r.output
    return Case(calc=case.calc, tree=case.tree,
                file=case.calc / "01_coarse" / "bench" / "bench-result.json")


def _co2_prepared(tmp_path, monkeypatch) -> Case:
    """The road's CO2 described as a SIESTA vibration and prepared: what
    each stage was prepared with, its optical values among it."""
    from support.road import CO2
    tree = road_tree(tmp_path, monkeypatch, structure=CO2)
    calc = described(tree, calculation="vibration", name="CO2")
    prep_groups(calc, 1)
    return Case(calc=calc, file=calc / "prepared-with.json", tree=tree)


def _transport_device(tmp_path, monkeypatch) -> Case:
    """The road's transport calculation, its device's group prepared too:
    its points read the composition record (`engines/transport.md`
    § 1.1)."""
    case = _transport(tmp_path, monkeypatch)
    prep_groups(case.calc, 2)
    return case


def _co2_written(*, by: Optional[str] = None, schema: Optional[str] = None):
    """The carried CO2's result written again by its one writer
    (`sidecars.spectra.write_spectra_payload`: the result and its data file
    from one payload) as another release wrote it: stating ``by`` as the
    molbuilder that wrote it, or its data file's version ``schema`` where
    that writer states it (`spectra.datafile.DATA_SCHEMA`) -- a data file
    written in memory does not open again to be edited."""
    def make(tmp_path, monkeypatch) -> Case:
        from molbuilder.sidecars.spectra import write_spectra_payload
        from molbuilder.spectra import datafile
        case = _co2(tmp_path, monkeypatch)
        result = case.calc / "01_freq" / "run-0" / "CO2.spectra.json"
        payload = json.loads(result.read_text())
        if by is not None:
            payload["molbuilder_version"] = by
        if schema is not None:
            monkeypatch.setattr(datafile, "DATA_SCHEMA", schema)
        write_spectra_payload(payload, result)
        return case
    return make


def _co2_optical_written(*, by: Optional[str] = None,
                         schema: Optional[str] = None,
                         without_gap: bool = False):
    """The carried CO2's optical calls written again by their one writer
    (`spectra.optical_data.write_optical_data`) from what their reader
    gives back, as another release wrote them (:func:`_co2_written`);
    ``without_gap``, as a release before 2.110.0 wrote them, its frames
    stating no HOMO-LUMO gap."""
    def make(tmp_path, monkeypatch) -> Case:
        from molbuilder.spectra import optical_data
        case = _co2(tmp_path, monkeypatch)
        if without_gap:
            stated = optical_data._frame_vars
            monkeypatch.setattr(
                optical_data, "_frame_vars", lambda label: tuple(
                    v for v in stated(label)
                    if v.name != "homo_lumo_gap_ev"))
        path = case.calc / "01_freq" / "run-0" / "CO2.optical.nc"
        result = json.loads(path.with_name("CO2.spectra.json").read_text())
        payload = {**optical_data.read_optical_data(path),
                   "engine": result["engine"]}
        if by is not None:
            payload["molbuilder_version"] = by
        if schema is not None:
            monkeypatch.setattr(optical_data, "DATA_SCHEMA", schema)
        optical_data.write_optical_data(payload, path)
        return case
    return make


def _raman_view(*, by: Optional[str] = None, schema: Optional[str] = None,
                without_share: bool = False):
    """The carried CO2's Raman view at 633 nm, as its export writes it --
    by the release ``by``, the one its writer states (the package's
    version), or of the version ``schema`` (`spectra.raman.RAMAN_SCHEMA`);
    ``without_share``, as 2.92.0 wrote it, its verdict stating no share
    (2.93.0's ``/verdict/share`` the one difference of its verdict)."""
    def make(tmp_path, monkeypatch) -> Case:
        import molbuilder
        from molbuilder.postprocess import export
        from molbuilder.spectra import raman
        case = _co2(tmp_path, monkeypatch)
        if by is not None:
            monkeypatch.setattr(molbuilder, "__version__", by)
        if schema is not None:
            monkeypatch.setattr(raman, "RAMAN_SCHEMA", schema)
        # ITS WRITER ALONE writes no share; the reader is this molbuilder's.
        with monkeypatch.context() as writing:
            if without_share:
                stated = raman._verdict_vars
                writing.setattr(raman, "_verdict_vars", lambda: tuple(
                    v for v in stated() if v.name != "share"))
            written = export(case.calc, tmp_path / "out", laser_nm=633.0)
        return Case(calc=case.calc, tree=case.tree,
                    file=written.path / "CO2.raman.nc")
    return make


def _pair(case: Case) -> Path:
    """The structure pair the road saved, by its sidecar."""
    from molbuilder.sidecars.molstruct import sidecar_path_for
    from support.road import STRUCTURE
    return sidecar_path_for(case.tree / STRUCTURE)


def _run_file(name: str):
    """The carried CO2's run's file ``name``."""
    def at(case: Case) -> Path:
        return case.calc / "01_freq" / "run-0" / name
    return at


# --------------------------------------------------------------------- #
#  How an older or a later release wrote each file                       #
# --------------------------------------------------------------------- #

#: THE TWO OPTICAL VALUES AS MOLBUILDER 2.100.0 WROTE THEM -- in Ry, each
#: item stating its unit (its catalogue: `git show v2.100.0:molbuilder/
#: data/catalogue.template.toml`).
_OPTICAL_2_100 = {"optical_energy_max": (3.0, "[0.5, 50.0]"),
                  "optical_broaden": (0.002, "[0.0005, 0.1]")}


def _template_2_100(path: Path) -> None:
    """A template as molbuilder 2.100.0 wrote it (`template@2`): its
    writer named, its optical cutoff and broadening in Ry."""
    _toml_set(path, None, "schema", '"molbuilder/template@2"')
    _toml_set(path, None, "written_by", '"2.100.0"')
    for name, (value, span) in _OPTICAL_2_100.items():
        for key, said in (("value", repr(value)), ("default", repr(value)),
                          ("unit", '"Ry"'), ("range", span)):
            _toml_set(path, name, key, said)


def _without_writer(path: Path) -> None:
    """A template as a molbuilder before 2.1.0 wrote it: no writer stated
    (`written_by`, written since 2.1.0)."""
    text = path.read_text(encoding="utf-8")
    head, sep, rest = text.partition("\n[")
    head = "\n".join(ln for ln in head.splitlines()
                     if not ln.startswith("written_by"))
    path.write_text(head + sep + rest, encoding="utf-8")


def _with_item(path: Path, block: str) -> None:
    """``block``, an item's table, at the end of the template."""
    path.write_text(path.read_text(encoding="utf-8").rstrip("\n")
                    + "\n\n" + block, encoding="utf-8")


def _retired_item(name: str, value: str) -> str:
    """An item a release since retired, as its template held it."""
    return (f"[item.{name}]\nkind = \"engine\"\ncategory = [\"procedure\"]\n"
            f"value = {value}\ndefault = {value}\n")


def _catalogue_item(name: str, value: str) -> str:
    """The catalogue's own table of ``name`` -- the item as a template held
    it, every declaration its writer copied from the catalogue -- its value
    ``value``."""
    from molbuilder.template import CATALOGUE
    text = CATALOGUE.read_text(encoding="utf-8")
    at = text.index(f"[item.{name}]\n")
    end = text.find("\n[", at + 1)
    block = text[at:len(text) if end < 0 else end + 1]
    lines = [ln for ln in block.splitlines()
             if not re.match(r"(value|default)\s*=", ln)]
    return "\n".join(lines + [f"value = {value}", f"default = {value}"]) + "\n"


def _template_2_0(path: Path) -> None:
    """A transport template as molbuilder 2.0.x wrote it (`template@2`): no
    writer stated, its device's broadening 0 -- then *not set* -- and the
    pseudopotential staging switch 2.10.0 retired."""
    _toml_set(path, None, "schema", '"molbuilder/template@2"')
    _without_writer(path)
    _toml_set(path, "negf_neq_eta_ev", "value", "0.0")
    _with_item(path, _retired_item("copy_psml", "true"))


#: FILES AN OLDER RELEASE'S OWN WRITER WROTE, the parts a row needs, copied
#: verbatim (each file says which release and how).
_OLDER = Path(__file__).parent / "data" / "older"


def _template_2_26(path: Path) -> None:
    """A SIESTA optimization's template as molbuilder 2.26.4 wrote it
    (`template@2`), before the job request: its run-setting items as that
    release's writer wrote them -- at the catalogue's default, unset, or
    marked a run card's row (`run_card`; a machine's answer, which 2.26.4
    kept valueless whatever was chosen) -- and the wall slack the person
    chose, 900 s."""
    _toml_set(path, None, "schema", '"molbuilder/template@2"')
    _toml_set(path, None, "written_by", '"2.26.4"')
    tables = (_OLDER / "template_2_26_4_run_settings.toml").read_text()
    start = tables.index("[item.wall_slack]")
    head, rest = tables[:start], tables[start:]
    rest = rest.replace('value = 600\nsource = "default"',
                        'value = 900\nsource = "person"', 1)
    assert 'value = 900' in rest, rest[:400]
    _with_item(path, head + rest)


def _template_2_88(path: Path) -> None:
    """A PySCF vibration's template as molbuilder 2.88.0 wrote it
    (`template@2`): its probe's fixed push as that release's writer wrote it
    (`data/older/template_2_88_0_probe_push.toml`), no probe temperature or
    nodes -- and a thermochemistry at 77 K, the person's."""
    _toml_set(path, None, "schema", '"molbuilder/template@2"')
    _toml_set(path, None, "written_by", '"2.88.0"')
    _without_item(path, "probe_temperature_K")
    _without_item(path, "probe_nodes")
    _toml_set(path, "temperature_K", "value", "77.0")
    _with_item(path, (_OLDER / "template_2_88_0_probe_push.toml").read_text())


def _template_2_91(path: Path) -> None:
    """A SIESTA vibration's template as molbuilder 2.91.0 wrote it
    (`template@2`, its optical values in Ry, as 2.100.0's): no Raman step
    -- a choice since 2.92.0 -- nor its share of the zero-point
    amplitude."""
    _template_2_100(path)
    _toml_set(path, None, "written_by", '"2.91.0"')
    _without_item(path, "raman_step")
    _without_item(path, "raman_step_zero_point_fraction")


def _without_item(path: Path, name: str) -> None:
    """The item ``name``'s table taken out of the template."""
    text = path.read_text()
    start = text.index(f"[item.{name}]")
    nxt = text.find("\n[item.", start + 1)
    path.write_text(text[:start] + (text[nxt + 1:] if nxt >= 0 else ""))


def _template_2_44(selection: str, listed: str = ""):
    """A SIESTA vibration's template as molbuilder 2.42.0-2.44.1 wrote it:
    its Raman modes chosen by the probe's selector -- ``selection``, one of
    that release's ``skip``, ``all``, ``explicit`` (``listed`` the modes) --
    and its window, no Compute IR, Compute Raman or Raman for (PySCF's then,
    2.45.0 SIESTA's)."""
    def made(path: Path) -> None:
        _toml_set(path, None, "schema", '"molbuilder/template@2"')
        _toml_set(path, None, "written_by", '"2.44.1"')
        for name in ("compute_ir", "compute_raman", "raman_modes",
                     "raman_freq_min_cm1", "raman_freq_max_cm1"):
            if f"[item.{name}]" in path.read_text():
                _without_item(path, name)
        _with_item(path, _retired_item("es_mode_selection",
                                       json.dumps(selection)))
        _with_item(path, _retired_item("es_explicit_indices",
                                       json.dumps(listed)))
        for name in ("freq_min_cm1", "freq_max_cm1"):
            _with_item(path, f"[item.{name}]\nkind = \"engine\"\n"
                             f"category = [\"procedure\"]\n")
    return made


def _set_toml(key: str, value: str, item: Optional[str] = None):
    def made(path: Path) -> None:
        _toml_set(path, item, key, value)
    return made


def _set_json(**keys):
    """A JSON record's top keys set -- ``None`` takes one away."""
    def made(path: Path) -> None:
        def edit(d):
            for k, v in keys.items():
                if v is None:
                    d.pop(k, None)
                else:
                    d[k] = v
        _json_edit(path, edit)
    return made


def _before(release: Optional[str], than: str) -> bool:
    """Whether ``release`` -- ``None``, one before 2.1.0 -- is before
    ``than``."""
    def parts(r):
        return tuple(int(x) for x in r.split("."))
    return release is None or parts(release) < parts(than)


def _dated_by_its_template(calc: Path, release: Optional[str]) -> None:
    """A description that states no writer, dated by its template (§ 6.1b,
    ``dated_by``: the two written together at describe), the template as
    ``release`` wrote it: its writer ``release`` -- ``None``, a template
    written before 2.1.0, which states none -- and its version that
    release's, @2 before 2.101.0."""
    template = next(calc.glob("*.template.toml"))
    if release is None:
        text = template.read_text(encoding="utf-8")
        template.write_text("".join(
            ln for ln in text.splitlines(keepends=True)
            if not re.match(r"written_by\s*=", ln)), encoding="utf-8")
    else:
        _toml_set(template, None, "written_by", f'"{release}"')
    if _before(release, "2.101.0"):
        _toml_set(template, None, "schema", '"molbuilder/template@2"')
    _json_edit(calc / "task.json", lambda d: d.pop("written_by", None))


def _as_before_2_27(calc: Path, release: Optional[str]) -> None:
    """A description as a molbuilder ``release`` before 2.27.0 wrote it
    (`task@1`): how it runs inside it -- its allocation, run card, reports,
    each stage's group and card -- no writer of its own, dated by its
    template (:func:`_dated_by_its_template`), and no `job-request.json`
    beside it."""
    _dated_by_its_template(calc, release)
    task = json.loads((calc / "task.json").read_text())
    request = json.loads((calc / "job-request.json").read_text())
    task["schema"] = "molbuilder/task@1"
    for key in ("allocation", "execution", "bench", "notify"):
        if request.get(key):
            task[key] = request[key]
    for st in task["stages"]:
        row = request["stages"][st["name"]]
        st["group"] = row["group"]
        if row.get("execution"):
            st["execution"] = row["execution"]
    (calc / "task.json").write_text(json.dumps(task, indent=2))
    (calc / "job-request.json").unlink()


def _task_2_26(case: Case) -> None:
    """A description as molbuilder 2.26.0 wrote it (:func:`_as_before_2_27`)."""
    _as_before_2_27(case.calc, "2.26.0")


def _described_by(release: Optional[str], edit: Callable[[dict], Any]):
    """The description as ``release`` wrote it -- dated by its template, and
    before 2.27.0 its job request in it (:func:`_as_before_2_27`) --
    holding what ``edit`` gives it."""
    def made(path: Path) -> None:
        if _before(release, "2.27.0"):
            _as_before_2_27(path.parent, release)
        else:
            _dated_by_its_template(path.parent, release)
        _json_edit(path, edit)
    return made


def _co2_override_in_ry(case: Case) -> None:
    """The carried CO2 as 2.100.0 described it: its template's optical
    values in Ry, and its stage's cutoff overridden in Ry beside it -- the
    description stating no writer, as no description did before 2.108.0
    (`execution/job-contracts.md` § 6.1b), so it is dated by its template."""
    _template_2_100(case.calc / "CO2.template.toml")

    def edit(task):
        task.pop("written_by", None)
        task["stages"][0]["overrides"]["optical_energy_max"] = 3.0
    _json_edit(case.calc / "task.json", edit)


def _plan_2_100(path: Path) -> None:
    """A plan as molbuilder 2.100.0 prepared it (`job-set@1`): each job
    without what its prep came to resolve at 2.101.0, nor the release that
    prepared it, no writer stated."""
    def edit(plan):
        plan["schema"] = "molbuilder/job-set@1"
        plan.pop("written_by", None)
        for job in plan["jobs"]:
            for key in ("group", "continues_from", "beside_deck",
                        "point_folders", "carried", "prepared_by"):
                job.pop(key)
    _json_edit(path, edit)


def _plan_2_109(path: Path) -> None:
    """A plan as molbuilder 2.109.2 prepared it: each job without the phases
    it takes over, which a job records since Refine Raman (2.110.0), nor the
    release that prepared it, and a SIESTA vibration's saying a re-run of it
    does not continue, as every release before 2.116.0 wrote it."""
    def edit(plan):
        plan["written_by"] = "2.109.2"
        for job in plan["jobs"]:
            job.pop("carried")
            job.pop("prepared_by")
            if job.get("phases"):
                job["resumes"] = False
    _json_edit(path, edit)


#: WHAT A JOB OF A PLAN MOLBUILDER 2.6 PREPARED HELD (`git show
#: v2.6.0:molbuilder/jobset/model.py`): its program among its resources,
#: its group its members' names -- before `members` (2.7.0), the scratch
#: folder (2.22.0), the program on the job (2.27.0) and its phases (2.42.0).
_JOB_2_6 = ("name", "script", "resources", "warm", "traits", "point",
            "finish", "resumes", "placement")


def _plan_2_6(path: Path) -> None:
    """A plan as molbuilder 2.6 prepared it (`job-set@1`)."""
    def edit(plan):
        plan["schema"] = "molbuilder/job-set@1"
        plan.pop("written_by", None)
        jobs = []
        for job in plan["jobs"]:
            old = {k: job[k] for k in _JOB_2_6 if k in job}
            old["resources"] = {**(job.get("resources") or {}),
                                "program": job.get("program")}
            old["group"] = [job["name"]]
            jobs.append(old)
        plan["jobs"] = jobs
    _json_edit(path, edit)


def _plan_2_56(path: Path) -> None:
    """A plan as molbuilder 2.56 prepared it (`job-set@1`): before what its
    prep came to resolve at 2.101.0, each job's resources holding the warm
    retry 2.60.0 retired."""
    _plan_2_100(path)

    def edit(plan):
        for job in plan["jobs"]:
            job["resources"] = {**(job.get("resources") or {}),
                                "continue_retries": 2}
    _json_edit(path, edit)


def _jobs(**keys):
    """Every job of a plan given ``keys`` -- ``None`` takes one away."""
    def made(path: Path) -> None:
        def edit(plan):
            for job in plan["jobs"]:
                for k, v in keys.items():
                    if v is None:
                        job.pop(k)
                    else:
                        job[k] = v
        _json_edit(path, edit)
    return made


def _prepared_with_2_100(path: Path) -> None:
    """What prep recorded as molbuilder 2.100.0 wrote it
    (`prepared-with@1`): each stage's points' folders, no flags, a SIESTA
    vibration's optical values in Ry."""
    def edit(record):
        record["schema"] = "molbuilder/prepared-with@1"
        record.pop("written_by", None)
        for entry in record["stages"].values():
            entry.pop("flags")
            entry["point_folders"] = None
            for name, (value, _span) in _OPTICAL_2_100.items():
                entry["settings"][name] = value
    _json_edit(path, edit)


def _machine(case: Case) -> Path:
    from molbuilder.scheduler import machine_scope_path
    return Path(machine_scope_path())


def _environment_1_x(path: Path) -> None:
    """A machine record as molbuilder 1.x wrote it (`environment@1`): its
    scheduler a word, no queues stated."""
    def edit(record):
        record["schema"] = "molbuilder/environment@1"
        record["scheduler"] = record["scheduler"]["kind"]
        record.pop("domains", None)
        record.pop("written_by", None)
    _json_edit(path, edit)


def _environment_2_10(path: Path) -> None:
    """A machine record as molbuilder 2.10.0 wrote it (`environment@2`):
    its scheduler a word, the kind's name."""
    def edit(record):
        record["schema"] = "molbuilder/environment@2"
        record["scheduler"] = record["scheduler"]["kind"]
        record.pop("written_by", None)
    _json_edit(path, edit)


def _pair_of(version: int, **more):
    """A pair's sidecar as the release writing ``version`` wrote it
    (`support.road.as_version_wrote`), ``more`` set (``None`` takes one
    away)."""
    from support.road import as_version_wrote

    def made(path: Path) -> None:
        def edit(d):
            as_version_wrote(d, version)
            for k, v in more.items():
                if v is None:
                    d.pop(k, None)
                else:
                    d[k] = v
        _json_edit(path, edit)
    return made


def _older_optical(path: Path) -> None:
    """The carried CO2's optical calls' data file as 2.119.0 shipped it,
    written by 2.115.0's own writer (`data/older/CO2_2_115_0.optical.nc`):
    each frame's state stated, every call *finished*."""
    path.write_bytes((_OLDER / "CO2_2_115_0.optical.nc").read_bytes())


def _older_pair(name: str):
    """A pair an older molbuilder's own writer wrote (`data/older/pairs/`,
    its commit in its name) in place of the road's: its geometry and its
    sidecar, as written."""
    def made(path: Path) -> None:
        xyz = path.with_name(path.name.replace(".molstruct.json", ".xyz"))
        older = _OLDER / "pairs"
        xyz.write_bytes((older / f"{name}.xyz").read_bytes())
        path.write_bytes((older / f"{name}.molstruct.json").read_bytes())
    return made


def _read_structure_acting(verb: str):
    """The road's structure read as an acting verb reads it -- describe
    reading the pair it describes from, prep a calculation's copy
    (`persist.acting`)."""
    def read(case: Case):
        from molbuilder.persist import acting
        with acting(verb):
            return _read_structure(case)
    return read


def _junction_v14(path: Path) -> None:
    """A composed junction as molbuilder 2.10.0–2.31 wrote it (version 14):
    its order record stating TranSIESTA's sort -- the first two atoms
    swapped -- and no atom map, which version 15 added."""
    from molbuilder.atom_permutation import SORT_TRANSPORT

    def edit(d):
        n = d["n_atoms_total"]
        swap = [1, 0, *range(2, n)]
        d["atom_order"] = {"key": SORT_TRANSPORT, "sorted_to_original": swap,
                           "original_to_sorted": swap}
    _json_edit(path, edit)
    _pair_of(14)(path)


def _pair_v6(path: Path) -> None:
    """A pair as version 6 wrote it: its held atoms a key of their own,
    beside the labels (`structure-molstruct.md` § 2, v7)."""
    _pair_of(6)(path)

    def edit(d):
        d["frozen_atoms"] = d["regions"].pop("frozen_atoms")
    _json_edit(path, edit)


def _pair_v12(path: Path) -> None:
    """A pair as version 12 wrote it: pinned by its file's bytes
    (`structure_hash`), not its geometry."""
    import hashlib
    xyz = path.with_name(path.name.replace(".molstruct.json", ".xyz"))
    _pair_of(12, structure_hash=hashlib.sha256(xyz.read_bytes())
             .hexdigest())(path)


def _result_of(version: int, by: str, *, without=(), **more):
    """A vibration result as molbuilder ``by`` wrote it at ``version``: the
    keys ``without`` names left out -- a mode's with ``modes[].`` -- and
    ``more`` set."""
    def made(path: Path) -> None:
        def edit(d):
            d["schema_version"] = version
            d["molbuilder_version"] = by
            for key in without:
                if key.startswith("modes[]."):
                    for m in d["modes"]:
                        m.pop(key[len("modes[]."):], None)
                elif key == "optical.step":
                    d["optical"].pop("step", None)
                else:
                    d.pop(key, None)
            d.update(more)
        _json_edit(path, edit)
    return made


def _relaxation_ending_as_run_state(path: Path) -> None:
    """A vibration result whose relaxation record is as molbuilder 2.119.0
    wrote it: what its relax call's output said of its end under
    ``run_state``, no ``file_ending`` beside it."""
    def edit(d):
        rec = d["relaxation"]["record"]
        rec["run_state"] = rec.pop("file_ending")
    _json_edit(path, edit)


def _pair_relaxed_as_2_119(path: Path) -> None:
    """The road's pair carrying a relaxation record as molbuilder 2.119.0
    wrote one: the carried CO2 run's, what its relax call's output said of
    its end moved under ``run_state``, no ``file_ending`` beside it, as
    :func:`_relaxation_ending_as_run_state` moves a result's."""
    from molbuilder import data_dir
    rec = dict(json.loads((data_dir() / "examples" / "vibration-frames-run"
                           / "CO2" / "01_freq" / "run-0"
                           / "CO2.spectra.json").read_text(
        encoding="utf-8"))["relaxation"]["record"])
    rec["run_state"] = rec.pop("file_ending")

    def edit(d):
        d.setdefault("info", {})["relaxation"] = rec
    _json_edit(path, edit)


_SINCE_19 = ("degenerate_sets",
             "modes[].polarizability_derivative_ang2_per_amu12")
#: WHAT A RESULT GAINED FROM VERSION 15 ON (the version audit's table): a
#: result of version 9 to 14 holds none of it.
_RESULT_SINCE_15 = (*_SINCE_19, "optical.step", "hessian_eh_per_bohr2",
                    "modes_thermal", "modes[].motion_share",
                    "modes[].largest_zero_point_move_ang",
                    "modes[].reduced_mass_amu",
                    "modes[].force_constant_mdyn_per_ang")

#: A VIBRATION RESULT AS 2.31.0 WROTE IT (version 9): before its atom index
#: map, its partial charges, its optical calls and each mode's dipole
#: derivative.
_RESULT_2_31 = _result_of(9, "2.31.0", without=(
    *_RESULT_SINCE_15, "atom_index_map", "partial_charges", "optical",
    "modes[].dipole_derivative_d_per_ang_amu12"))


def _activity_by_the_widest_gap(path: Path) -> None:
    """A result as molbuilder 2.91.0 wrote it (version 17): before the
    degenerate sets, the Raman step, and today's activity rule -- one
    mode's Raman verdict the other way, as the widest-gap rule may have
    put it."""
    _result_of(17, "2.91.0", without=(*_SINCE_19, "optical.step"))(path)

    def edit(d):
        d["modes"][-1]["raman_active"] = not d["modes"][-1]["raman_active"]
    _json_edit(path, edit)


def _stopped_in_its_optical_calls(path: Path) -> None:
    """A result as molbuilder 2.119.0 wrote it of a run stopped in its
    optical calls: as its force constants' record step wrote it -- the one
    write before the run's finish, which a stopped run never reaches -- its
    Raman phase *running* and every call *pending*, the equilibrium's and
    each mode's two sides' -- each call's state a copy the result no longer
    holds (`engines/vibration.md` § 4.9, § 6.2)."""
    def edit(d):
        d["phase_raman"] = "running"
        d["optical"]["reference"] = "pending"
        for m in d["optical"]["modes"]:
            m["plus"] = m["minus"] = "pending"
    _json_edit(path, edit)


# --------------------------------------------------------------------- #
#  The doors                                                             #
# --------------------------------------------------------------------- #

def _cli(*words):
    """A command a person types; ``{calc}`` its calculation's folder,
    ``{file}`` the row's file."""
    def door(case: Case, capsys) -> Met:
        return _typed(capsys, *(str(w).format(calc=case.calc, file=case.file)
                                for w in words))
    return door


_PREP = _cli("jobset", "prep", "task", "--group", "1", "--bundle", "{calc}",
             "--target", "this")
_STATUS = _cli("jobset", "status", "--bundle", "{calc}")
_LAUNCH = _cli("jobset", "launch", "task", "--group", "1", "--mode",
               "direct", "--dry-run", "--bundle", "{calc}")
_MACHINES = _cli("jobset", "machines")
_DESCRIBE = _cli("describe", "--structure", "P/structure/structure.xyz",
                 "--bundle", "P/optimization/again", "--engine", "siesta",
                 "--name", "again", "--calculation", "optimization",
                 "--psml-lib", "pseudopotential")


def _route(route: str, **query):
    def door(case: Case, capsys) -> Met:
        return _asked(route, **{k: str(v).format(calc=case.calc)
                                for k, v in query.items()})
    return door


def _script(read):
    """A script's reader of the row's case."""
    def door(case: Case, capsys) -> Met:
        return _scripted(lambda: read(case))
    return door


def _H2_TEMPLATE(case: Case) -> Path:
    return case.calc / "H2.template.toml"


def _spin_total_before_m6(path: Path) -> None:
    """A template as a molbuilder before M6 (2026-09-29) wrote SIESTA's
    total spin: under `spin_total`, today's `unpaired_electrons`."""
    text = path.read_text()
    assert "[item.unpaired_electrons]" in text, path
    path.write_text(text.replace("[item.unpaired_electrons]",
                                 "[item.spin_total]"))


def _one(met: Met, name: str):
    from molbuilder.template import one
    return one(met.answer, name)


def _PLAN(case: Case) -> Path:
    return case.calc / "job-set.json"


def _composed_2_9(path: Path) -> None:
    """A composition record as molbuilder 2.9 wrote it
    (`slot-provenance@1`): its keys the same, its writer not stated."""
    def edit(record):
        record["schema"] = "molbuilder/slot-provenance@1"
        record.pop("written_by", None)
    _json_edit(path, edit)


def _composed_2_5(path: Path) -> None:
    """A composition record as molbuilder 2.5.0 wrote it
    (`slot-provenance@1`): whether its copy was centred in its cell
    (``centre_junction``, retired at 2.6.0), its writer not stated."""
    def edit(record):
        record["schema"] = "molbuilder/slot-provenance@1"
        record.pop("written_by", None)
        record["centre_junction"] = False
    _json_edit(path, edit)


def _job_resources_key(path: Path) -> None:
    """A plan whose first job's resources hold a key this molbuilder does
    not know -- a hand's ``memory``, or a later molbuilder's."""
    def edit(plan):
        plan["jobs"][0].setdefault("resources", {})["memory"] = "256G"
    _json_edit(path, edit)


def _placed_while_launching(case: Case):
    """What a run's folder is, asked while launching (`calcdirs.read`
    inside `persist.acting`)."""
    from molbuilder import calcdirs
    from molbuilder.persist import acting
    with acting("launch"):
        return calcdirs.read(case.file.parent)


def _stage_record_key(path: Path) -> None:
    """A prep record whose first stage holds a key this molbuilder does not
    know."""
    def edit(record):
        next(iter(record["stages"].values()))["colour"] = "red"
    _json_edit(path, edit)


def _atom_index_map(case: Case):
    """The map `atom-index` answers for the row's file
    (`postprocess.atom_index_map`)."""
    from molbuilder.postprocess import atom_index_map
    return atom_index_map(case.file)


def _bench_result(case: Case):
    """The benchmark result read by its reader -- what a person's script
    reads of it (`bench.result.BenchResult`)."""
    from molbuilder.bench.result import BenchResult
    return BenchResult.from_dict(json.loads(case.file.read_text()))


def _read_template(case: Case):
    from molbuilder.template import read_template
    return read_template(case.file.read_text(encoding="utf-8"))


def _item(name: str):
    def value(met: Met) -> Any:
        from molbuilder.template import one
        return one(met.answer, name).value
    return value


def _opened(case: Case):
    from molbuilder.calculation import open as open_calculation
    return open_calculation(case.calc)


def _config_of_template(case: Case):
    """The calculation's configuration, from its template as a reading door
    reads it (`template.config_from_template`)."""
    from molbuilder.template import config_from_template
    from molbuilder.validation.task import config_class_for
    calc = _opened(case)
    return config_from_template(calc.template.text, config_class_for(calc.task))


def _read_structure(case: Case):
    from molbuilder.postprocess import read_structure
    from support.road import STRUCTURE
    return read_structure(case.tree / STRUCTURE)[0]


def _read_result(case: Case):
    from molbuilder.sidecars.spectra import parse_spectra_json
    return parse_spectra_json(str(case.file))


def _read_with(reader: str):
    def read(case: Case):
        from molbuilder import postprocess
        return getattr(postprocess, reader)(case.file)
    return read


def _atom_map(geometry: Callable[[Case], Path]):
    """What a pair states of its atoms' order, read by the one door
    (`atom_index.atom_index_map`)."""
    def read(case: Case):
        from molbuilder.atom_index import atom_index_map
        return atom_index_map(geometry(case))
    return read


def _junction(case: Case) -> Path:
    """The transport calculation's composed junction, by its sidecar."""
    found = sorted(case.calc.glob("*.molstruct.json"))
    assert len(found) == 1, found
    return found[0]


def _task_of(case: Case):
    from molbuilder.task import of
    return of(case.calc)


def _compared_as_a_reuse(case: Case) -> List[str]:
    """What a reuse comparing the calculation's junction with its record is
    told (`transport.reuse`, the Transport tab's frame-set pick): the
    composition's own words for why it serves none
    (`compose.load_compose_record`'s ``why``)."""
    from molbuilder.jobset.rung import citation_of
    from molbuilder.task import of
    from molbuilder.transport.compose import load_compose_record
    task, why = of(case.calc), []
    load_compose_record(case.calc, citation=citation_of(task), why=why,
                        swap_electrodes=task.swap_electrodes)
    return why


def _probed(case: Case):
    """This machine's record as the probe reads it before it writes it
    again (an acting verb, `probe`)."""
    from molbuilder.persist import acting
    from molbuilder.scheduler import read_environment
    with acting("probe"):
        return read_environment(_machine(case))


def _approx(value):
    return pytest.approx(value, rel=1e-9)


# --------------------------------------------------------------------- #
#  The rows                                                              #
# --------------------------------------------------------------------- #

@dataclass(frozen=True)
class Row:
    """ONE FILE AT ONE DOOR: how the road makes it, which file of it the
    row gives another release's shape (``file``, from the case; the case's
    own when ``None``), how (``made``), the door, and what the door does --
    ``refused``, the words of its refusal, or ``None``, it reads -- the
    words among its notes, the words never among them, and what it read
    (``read``: a function of what the door answered, and the value it
    must give)."""
    make: Callable
    made: Optional[Callable]
    door: Callable
    refused: Optional[tuple] = None
    noted: tuple = ()
    not_noted: tuple = ()
    file: Optional[Callable] = None
    read: Optional[tuple] = None
    #: Words a refusal says exactly once -- its file, its job: a refusal
    #: names the file once (`job-contracts.md` § 6.1b).
    once: tuple = ()


_ROWS: Dict[str, Row] = {
    # ---- the template (`engines/template.md` § 4) -------------------- #
    "template: 2.100.0's optical values in Ry, read in eV": Row(
        _co2, _template_2_100, _script(_read_template),
        noted=("written as molbuilder/template@2",
               "item.optical_energy_max: before version 3",
               "item.optical_broaden: before version 3", "read in eV"),
        read=((_item("optical_energy_max"), _approx(3.0 * RY_EV)),
              (_item("optical_broaden"), _approx(0.002 * RY_EV)))),
    "template: 2.0.x's, no writer stated: its 0 broadening read as not set, "
    "its staging switch said": Row(
        _transport_described, _template_2_0, _script(_read_template),
        noted=("item.negf_neq_eta_ev.value: before molbuilder 2.1.0",
               "read as not set", "item.copy_psml is not read",
               "it held true"),
        read=((_item("negf_neq_eta_ev"), None),)),
    "template: an item renamed, read under its name now": Row(
        _transport_described,
        lambda p: p.write_text(p.read_text().replace(
            "[item.electrodes_bulk]", "[item.elecs_bulk]")),
        _script(_read_template),
        noted=("item.elecs_bulk: read as electrodes_bulk",),
        read=((lambda met: _one(met, "electrodes_bulk").name,
               "electrodes_bulk"),)),
    "template: an item's limit of 2.76, said and prepared on": Row(
        _h2, _set_toml("at_least", '{ value = 50.0, why = "a floor" }',
                       "mesh_cutoff"), _PREP, file=_H2_TEMPLATE,
        noted=("item.*.at_least is not read",)),
    "template: the pseudopotential folder's mark of 2.69, said and prepared on":
        Row(_h2, _set_toml("required", '["optimization", "vibration"]',
                           "psml_lib"), _PREP, file=_H2_TEMPLATE,
            noted=("item.*.required is not read",)),
    "template: 2.26.4's run settings, said with each value at Task setup":
        Row(_h2, _template_2_26,
            _route("/api/task-setup/folder", dir="{calc}"),
            file=_H2_TEMPLATE,
            noted=("item.wall_slack is not read",
                   "a run setting is the job request's since 2.27.0",
                   "it held 900"),
            not_noted=("item.mpi_np",)),
    "template: 2.26.4's run settings, said and prepared on": Row(
        _h2, _template_2_26, _PREP, file=_H2_TEMPLATE,
        noted=("item.wall_slack is not read", "it held 900"),
        not_noted=("unknown key 'run_card'",)),
    "template: an item misspelt after its group was prepared, refused at "
    "prep naming the file": Row(
        _h2_prepared, lambda p: p.write_text(p.read_text().replace(
            "[item.mesh_cutoff]", "[item.mesh_cutof]")), _PREP,
        file=_H2_TEMPLATE,
        refused=("H2/H2.template.toml: unknown key 'mesh_cutof'",)),
    "template: 2.44's Raman selector on SIESTA, all, read as Compute "
    "Raman for every mode, as 2.100.0 read it": Row(
        _co2_described, _template_2_44("all"), _script(_read_template),
        noted=("item.es_mode_selection: a SIESTA vibration's Raman modes "
               "chosen by the probe's selector",
               "read as Compute IR intensities on and Compute Raman "
               "intensities and Raman for"),
        not_noted=("es_explicit_indices",),
        read=((lambda met: _one(met, "compute_raman").value, True),
              (lambda met: _one(met, "raman_modes").value, "all"),
              (lambda met: _one(met, "compute_ir").value, True))),
    "template: 2.44's Raman selector on SIESTA, skip, read as no Raman": Row(
        _co2_described, _template_2_44("skip"), _script(_read_template),
        read=((lambda met: _one(met, "compute_raman").value, False),)),
    "template: 2.44's Raman selector on SIESTA, a list of modes, refused at "
    "prep": Row(
        _co2_described, _template_2_44("explicit", "1, 3"), _PREP,
        refused=("item.es_mode_selection is not read", "which decided the run",
                 "take it out of the template",
                 "an explicit list of modes as a frequency range")),
    "template: 2.88.0's probe push, read as the probe at the "
    "thermochemistry's temperature": Row(
        _h2_pyscf_vibration, _template_2_88, _script(_read_template),
        noted=("item.displacement_amplitude_ang: before molbuilder 2.89.0",
               "read as the probe at the nodes of each mode's thermal state",
               "the person's decision, 2026-11-22"),
        read=((lambda met: _one(met, "probe_temperature_K").value, 77.0),)),
    "template: 2.88.0's probe push, prepared on": Row(
        _h2_pyscf_vibration, _template_2_88, _PREP,
        noted=("item.displacement_amplitude_ang: before molbuilder 2.89.0",)),
    "template: 2.91.0's SIESTA vibration, its Raman step no choice yet, "
    "read as the force-constant step, not chosen": Row(
        _co2_described, _template_2_91, _script(_read_template),
        noted=("item.raman_step: before molbuilder 2.92.0",
               "the Raman step was the force-constant step, the only rule "
               "there was", "read as the force-constant step"),
        read=((lambda met: [(it.value, it.source) for it in met.answer.items
                            if it.name == "raman_step"],
               [("force_constant_step", "default")]),)),
    "template: SIESTA's total spin under its name before M6, read as "
    "today's": Row(
        _h2, _spin_total_before_m6, _script(_read_template),
        file=_H2_TEMPLATE,
        read=((lambda met: _one(met, "unpaired_electrons").name,
               "unpaired_electrons"),)),
    "template: an item's key it does not know, said at Task setup": Row(
        _h2, _set_toml("colour", '"red"', "mesh_cutoff"),
        _route("/api/task-setup/folder", dir="{calc}"), file=_H2_TEMPLATE,
        # WHOSE FILE THE NOTE IS (§ 6.1b): the template's, by its name.
        noted=("H2.template.toml: mesh_cutoff: unknown key 'colour'",
               "not read")),
    "template: an item the schema does not know, said where it is read": Row(
        _h2, lambda p: _with_item(p, _catalogue_item("mesh_cutoff", "100.0")
                                  .replace("[item.mesh_cutoff]",
                                           "[item.a_later_item]")),
        _script(_config_of_template),
        file=_H2_TEMPLATE,
        noted=("H2.template.toml", "a_later_item", "not read")),
    "template: an item's key it does not know, refused at prep": Row(
        _h2, _set_toml("colour", '"red"', "mesh_cutoff"), _PREP,
        file=_H2_TEMPLATE, refused=("unknown key 'colour'",)),
    # A KEY AT THE TEMPLATE'S TOP is said as an item's is, and refused at
    # prep: with the versions frozen, the key check is what tells a later
    # molbuilder's template (§ 6.1b).
    "template: a key it does not know at its top, said at Task setup": Row(
        _h2, _set_toml("colour", '"red"'),
        _route("/api/task-setup/folder", dir="{calc}"), file=_H2_TEMPLATE,
        noted=("H2.template.toml", "unknown key 'colour'", "not read")),
    "template: a key it does not know at its top, refused at prep": Row(
        _h2, _set_toml("colour", '"red"'), _PREP,
        file=_H2_TEMPLATE, refused=("unknown key 'colour'",)),
    "template: a later molbuilder's, read": Row(
        _h2, _set_toml("schema", '"molbuilder/template@4"'),
        _script(_read_template), file=_H2_TEMPLATE,
        noted=("molbuilder/template@4", *_LATER_READ)),
    "template: a later molbuilder's, refused at prep": Row(
        _h2, _set_toml("schema", '"molbuilder/template@4"'), _PREP,
        file=_H2_TEMPLATE, refused=("molbuilder/template@4", *_LATER)),
}

_ROWS.update({
    # ---- the description (`engines/stages.md` § 6) ------------------- #
    "description: a stage's optical cutoff in Ry beside 2.100.0's "
    "template, read in eV": Row(
        _co2, lambda p: None, _script(lambda c: __import__(
            "molbuilder.task", fromlist=["of"]).of(c.calc)),
        file=lambda c: c.calc / "task.json",
        noted=("stages[].overrides.optical_energy_max: before molbuilder "
               "2.101.0", "read in eV"),
        read=((lambda met: met.answer.stages[0].overrides[
            "optical_energy_max"], _approx(3.0 * RY_EV)),)),
    "description: 2.26.0's, how it runs inside it, read without it": Row(
        _h2, lambda p: None, _STATUS,
        noted=("written as molbuilder/task@1", "execution is not read",
               "stages[].group is not read", "job-request.json")),
    "run's folder record: a key it does not know, said by status, the file "
    "named": Row(
        _h2_prepared, _set_json(colour="red"), _STATUS,
        file=lambda c: c.calc / "01_coarse" / "run-0" / "calcdir.json",
        noted=("calcdir.json: unknown key 'colour'", "not read")),
    # REFUSED ACTING, never an unclaimed folder: the acting refusal goes
    # through the reader's None for a record that does not read.
    "run's folder record: a key it does not know, refused by its reader "
    "inside launch's acting": Row(
        _h2_prepared, _set_json(colour="red"), _script(_placed_while_launching),
        file=lambda c: c.calc / "01_coarse" / "run-0" / "calcdir.json",
        refused=("calcdir.json", "unknown key 'colour'")),
    "description: a key it does not know, said by status": Row(
        _h2, _set_json(colour="red"), _STATUS,
        noted=("unknown key 'colour'", "not read")),
    "description: a key it does not know, refused at prep": Row(
        _h2, _set_json(colour="red"), _PREP,
        refused=("unknown key 'colour'",)),
    "description: a later molbuilder's, read by status": Row(
        _h2, _set_json(schema="molbuilder/task@3"), _STATUS,
        noted=("molbuilder/task@3", *_LATER_READ)),
    "description: a later molbuilder's, refused at prep": Row(
        _h2, _set_json(schema="molbuilder/task@3"), _PREP,
        refused=("molbuilder/task@3", *_LATER)),
    "description: a stage's on/off, retired, said by status": Row(
        _h2, _described_by(None, lambda d: [
            st.update(enabled=True) for st in d["stages"]]), _STATUS,
        noted=("stages[].enabled is not read",)),
    "description: a stage switched off before 2026-10-03, left out": Row(
        _h2, _described_by(None, lambda d: d["stages"][-1].update(
            enabled=False)), _script(_task_of),
        noted=("a stage switched off (enabled: false)",
               "left out: it did not run"),
        read=((lambda met: len(met.answer.stages), 1),)),
    "description: one stating no kind before 2026-10-06, read as an "
    "optimization": Row(
        _h2, _described_by(None, lambda d: d.pop("calculation")), _STATUS,
        noted=("calculation: before molbuilder 2.1.0, not stated",
               "read as an optimization")),
    "description: a transport one stating no voltages before 2.16.3, read "
    "as the single bias": Row(
        _transport_described, _described_by("2.16.2",
                                            lambda d: d.pop("bias")),
        _script(_task_of), file=lambda c: c.calc / "task.json",
        noted=("bias: before molbuilder 2.16.3, no voltages",
               "read as [0.0]"),
        read=((lambda met: list(met.answer.bias), [0.0]),)),
    "description: a SIESTA vibration's relax stage of 2.27-2.41, said when "
    "read": Row(
        _co2, _described_by("2.41.0", lambda d: d["stages"].insert(
            0, {**d["stages"][0], "name": "relax", "overrides": {}})),
        _script(_task_of), file=lambda c: c.calc / "task.json",
        noted=("stages: before molbuilder 2.42.0",
               "its relaxation a stage of its own, 'relax'",
               "describe and prep refuse it"),
        read=((lambda met: [st.name for st in met.answer.stages],
               ["relax", "freq"]),)),
    "description: the bias's treatment of 2026-10-08, read as the low-bias "
    "switch": Row(
        _transport_described,
        _set_json(bias={"voltages_v": [0.0, 0.1], "treatment": "low-bias"}),
        _script(_task_of), file=lambda c: c.calc / "task.json",
        noted=("bias.treatment", "read as low_bias_approximation"),
        read=((lambda met: met.answer.low_bias_approximation, True),)),
    "description: a stage's override under a name renamed, read under its "
    "name now": Row(
        _h2, lambda p: _json_edit(p, lambda d: (
            d.__setitem__("varies", [*d["varies"], "spin_total"]),
            d["stages"][0]["overrides"].__setitem__("spin_total", 0))),
        _script(_task_of),
        noted=("read as unpaired_electrons",
               "read under their names now"),
        read=((lambda met: met.answer.stages[0].overrides.get(
            "unpaired_electrons"), 0),
              (lambda met: "unpaired_electrons" in met.answer.varies,
               True))),
    "description: 2.26.0's stage card restart, read as its override": Row(
        _h2, lambda p: None, _script(_task_of),
        noted=("a run card's restart and density_fit",
               "read as the overrides of the stages that read them"),
        read=((lambda met: met.answer.stages[0].overrides.get("restart"),
               "clean"),
              (lambda met: "restart" in met.answer.varies, True))),
    "description: 2.26.4's, its calculation card's restart read as every "
    "stage's override": Row(
        _h2, lambda p: None, _script(_task_of),
        noted=("a run card's restart and density_fit",),
        read=((lambda met: {st.overrides.get("restart")
                            for st in met.answer.stages}, {"clean"}),
              (lambda met: "restart" in met.answer.varies, True))),
    "description: 2.26.4's PySCF vibration, its calculation card's restart "
    "on no stage that does not read it": Row(
        _h2_pyscf_vibration, lambda p: None, _script(_task_of),
        read=((lambda met: [st.overrides.get("restart")
                            for st in met.answer.stages], [None]),
              (lambda met: [st.overrides.get("density_fit")
                            for st in met.answer.stages], [False]))),
    "description: 2.26.4's, its job request proposed by Task setup from "
    "its own run cards and the template's chosen wall slack": Row(
        _h2, lambda p: None, _route("/api/task-setup/folder", dir="{calc}"),
        noted=("its job request, held there before 2.27.0, proposed as "
               "job-request.json", "the template's wall_slack = 900"),
        read=((lambda met: json.loads(met.answer["proposed"]["request"])[
            "execution"].get("wall_slack"), 900),
              (lambda met: json.loads(met.answer["proposed"]["request"])[
                  "execution"].get("mpi_np"), 2))),
    "description: 2.6.0's, no job request's key, the run setting its "
    "template records proposed where today's default differs": Row(
        _water_2_6_0, None, _route("/api/task-setup/folder", dir="{calc}"),
        noted=("H2O-opt/task.json: no job request held there",
               'the template\'s diag_algorithm = "ScaLAPACK" on the '
               "calculation's run card"),
        read=((lambda met: json.loads(met.answer["proposed"]["request"])[
            "execution"].get("diag_algorithm"), "ScaLAPACK"),
              (lambda met: "use_gpu" in json.loads(
                  met.answer["proposed"]["request"])["execution"], False))),
    "description: 2.26.0's, a door that needs its job request refused "
    "naming Task setup's Save": Row(
        _h2, lambda p: None,
        _script(lambda c: _opened(c).held("request")),
        refused=("holds no job-request.json",
                 "Task setup's Save writes the job request")),

    # ---- the plan (`jobset/model.py`) -------------------------------- #
    "plan: 2.100.0's, its jobs without what prep resolves, read by status":
        Row(_h2_prepared, _plan_2_100, _STATUS, file=_PLAN,
            noted=("written as molbuilder/job-set@1",
                   "not stated before version 2: jobs[].group",
                   "jobs[].beside_deck")),
    "plan: 2.100.0's, status saying its stage is prepared again": Row(
        _h2_prepared, _plan_2_100, _STATUS, file=_PLAN,
        read=((lambda met: "was prepared by a molbuilder before 2.101.0"
               in met.said, True),
              (lambda met: "ready to launch" in met.said, False),
              (lambda met: "group None" in met.said, False))),
    "plan: 2.100.0's, its group offered again by prep's one answer": Row(
        _h2_prepared, _plan_2_100,
        _script(lambda c: [g.needs_prep for g in __import__(
            "molbuilder.jobset.ready", fromlist=["task_state"]).task_state(
                _opened(c)).groups if g.number == 1]),
        file=_PLAN, read=((lambda met: met.answer, [True]),)),
    "plan: 2.100.0's, refused by launch naming prep": Row(
        _h2_prepared, _plan_2_100, _LAUNCH, file=_PLAN,
        refused=("not stated before version 2: jobs[].group",
                 "prepare it again (`molbuilder jobset prep`)")),
    "plan: 2.109.2's SIESTA vibration, what a stage takes over read as the "
    "relaxation alone, said": Row(
        _co2_prepared, _plan_2_109,
        _script(lambda c: _opened(c).job("freq").carried), file=_PLAN,
        noted=("jobs[].carried",
               "read as the relaxation alone"),
        read=((lambda met: met.answer, ["relax"]),)),
    "plan: 2.109.2's of no run in phases, what a stage takes over read as "
    "none, unsaid": Row(
        _h2_prepared, _plan_2_109, _STATUS, file=_PLAN,
        not_noted=("jobs[].carried", "prepare it again")),
    "plan: 2.56's, the warm retry in its jobs, said and prepared on": Row(
        _h2_prepared, _plan_2_56, _PREP, file=_PLAN,
        noted=("jobs[].resources.continue_retries is not read",
               "the run script's warm retry, retired at 2.60.0")),
    "plan: version 2's lacking what every plan since states, left out, "
    "the calculation opened": Row(
        _h2_prepared, _jobs(beside_deck=None), _script(_opened), file=_PLAN,
        noted=("it states no jobs[].beside_deck, which every file since "
               "version 2 states", "prepare it again (`molbuilder jobset prep`)"),
        read=((lambda met: met.answer.jobset, None),)),
    "plan: 2.6's, its members its group and its program in its "
    "resources, read as 2.100.0 read them": Row(
        _h2_prepared, _plan_2_6, _script(_opened), file=_PLAN,
        noted=("a job's members were its group before 2.7.0",
               "read as its members and its program",
               "jobs[].phases: before version 2",
               "a prep before 2.42.0 knew no run in phases"),
        not_noted=("unknown key",),
        read=((lambda met: [j.members == [j.name]
                            for j in met.answer.jobset.jobs],
               [True]),
              (lambda met: [j.phases for j in met.answer.jobset.jobs],
               [None]))),
    "plan: 2.6's, prepared on": Row(
        _h2_prepared, _plan_2_6, _PREP, file=_PLAN,
        noted=("a job's members were its group before 2.7.0",)),
    "plan: 2.6's, refused by launch naming prep": Row(
        _h2_prepared, _plan_2_6, _LAUNCH, file=_PLAN,
        refused=("not stated before version 2",
                 "prepare it again (`molbuilder jobset prep`)")),
    "plan: a job's key it does not know, said by status": Row(
        _h2_prepared, _jobs(colour="red"), _STATUS, file=_PLAN,
        noted=("unknown key 'colour'", "not read")),
    "plan: a job's key it does not know, refused by launch": Row(
        _h2_prepared, _jobs(colour="red"), _LAUNCH, file=_PLAN,
        refused=("unknown key 'colour'",)),
    "plan: a later molbuilder's, read by status": Row(
        _h2_prepared, _set_json(schema="molbuilder/job-set@3"), _STATUS,
        file=_PLAN, noted=("molbuilder/job-set@3", *_LATER_READ)),
    "plan: a later molbuilder's, refused by launch": Row(
        _h2_prepared, _set_json(schema="molbuilder/job-set@3"), _LAUNCH,
        file=_PLAN, refused=("molbuilder/job-set@3", *_LATER)),
    "plan: a key it does not know in a job's resources, refused by launch, "
    "the file and the job named once": Row(
        _h2_prepared, _job_resources_key, _LAUNCH, file=_PLAN,
        refused=("H2/job-set.json: job ", "'s resources: unknown key "
                 "'memory'", "prepare it again (`molbuilder jobset prep`)"),
        once=("job-set.json", "job '")),

    # ---- what each stage was prepared with --------------------------- #
    "prepared-with: 2.100.0's, its optical values in Ry, read in eV": Row(
        _co2_prepared, _prepared_with_2_100,
        _script(lambda c: __import__(
            "molbuilder.jobset.prepared_with",
            fromlist=["read"]).read(c.calc)),
        noted=("written as molbuilder/prepared-with@1",
               "stages.*.flags: a stage prepared before 2.101.0 recorded no "
               "command-line values -- read as none recorded",
               "stages.*.settings.optical_energy_max: before version 2",
               "read in eV"),
        not_noted=("point_folders",),
        read=((lambda met: met.answer["freq"]["settings"][
            "optical_energy_max"], _approx(3.0 * RY_EV)),
              (lambda met: met.answer["freq"]["settings"][
                  "optical_broaden"], _approx(0.002 * RY_EV)))),
    "prepared-with: 2.100.0's, its optical values no setting of an "
    "optimization, no change said by status": Row(
        _h2_prepared, _prepared_with_2_100, _STATUS,
        file=lambda c: c.calc / "prepared-with.json",
        noted=("stages.*.settings.optical_energy_max: before version 2",),
        read=((lambda met: "changed since prepared" in met.said, False),)),
    "prepared-with: version 2's keeping a stage prepared before 2.101.0, "
    "read": Row(
        _h2_prepared, lambda p: _json_edit(p, lambda d: [
            e.pop("flags") for e in d["stages"].values()]),
        _script(lambda c: __import__(
            "molbuilder.jobset.prepared_with",
            fromlist=["read"]).read(c.calc)),
        file=lambda c: c.calc / "prepared-with.json",
        noted=("read as none recorded",),
        read=((lambda met: [e.get("flags") for e in met.answer.values()],
               [{}]),)),
    # A RECORD PREP ONLY COMPARES AND WRITES AGAIN is read as reading reads
    # it (§ 6.1b, *Acting*): its stage's key said, the prep made.
    "prepared-with: a stage's key it does not know, said by prep, prepared "
    "on": Row(
        _h2_prepared, _stage_record_key, _PREP,
        file=lambda c: c.calc / "prepared-with.json",
        noted=("H2/prepared-with.json: stage 'coarse': unknown key 'colour'",
               "not read")),
    "prepared-with: a key it does not know at its top, said by launch, "
    "compared": Row(
        _h2_prepared, _set_json(colour="red"), _LAUNCH,
        file=lambda c: c.calc / "prepared-with.json",
        noted=("H2/prepared-with.json: unknown key 'colour'",),
        read=((lambda met: "not compared" in met.said, False),)),
    "prepared-with: a key it does not know at its top, said by status": Row(
        _h2_prepared, _set_json(colour="red"), _STATUS,
        file=lambda c: c.calc / "prepared-with.json",
        noted=("H2/prepared-with.json: unknown key 'colour'", "not read")),
    "prepared-with: a later molbuilder's, read by status": Row(
        _h2_prepared, _set_json(schema="molbuilder/prepared-with@3"),
        _STATUS, file=lambda c: c.calc / "prepared-with.json",
        noted=("molbuilder/prepared-with@3", *_LATER_READ)),

    # ---- this machine's record (`configuration.md` § 5) -------------- #
    "machine record: 2.10.0's, its scheduler a word, read as its block":
        Row(_h2, _environment_2_10, _MACHINES, file=_machine,
            noted=("scheduler: before version 3, it was a word, the "
                   "scheduler's kind -- read as that kind's block",)),
    "machine record: 2.10.0's, prepared on": Row(
        _h2, _environment_2_10, _PREP, file=_machine,
        noted=("scheduler: before version 3",)),
    "machine record: 1.x's, no queues stated, said by machines": Row(
        _h2, _environment_1_x, _MACHINES, file=_machine,
        noted=("not stated before version 2: domains",)),
    "machine record: 1.x's, no queues stated, refused at prep": Row(
        _h2, _environment_1_x, _PREP, file=_machine,
        refused=("not stated before version 2: domains",
                 "probe --write")),
    "machine record: 1.x's, read by the probe that writes its queues": Row(
        _h2, _environment_1_x, _script(_probed), file=_machine,
        noted=("not stated before version 2: domains",),
        read=((lambda met: met.answer is not None, True),)),
    "machine record: a key it does not know, said by machines": Row(
        _h2, _set_json(colour="red"), _MACHINES, file=_machine,
        noted=("unknown key 'colour'", "not read")),
    "machine record: a key it does not know, refused at prep": Row(
        _h2, _set_json(colour="red"), _PREP, file=_machine,
        refused=("unknown key 'colour'",)),
    "machine record: a later molbuilder's, read by machines": Row(
        _h2, _set_json(schema="molbuilder/environment@4"), _MACHINES,
        file=_machine, noted=("molbuilder/environment@4", *_LATER_READ)),
    "machine record: a later molbuilder's, refused at prep": Row(
        _h2, _set_json(schema="molbuilder/environment@4"), _PREP,
        file=_machine, refused=("molbuilder/environment@4", *_LATER)),

    # ---- the structure pair (`model/structure-molstruct.md` § 2) ----- #
    "pair: version 12's, before its geometry was pinned, opened unchecked":
        Row(_h2, _pair_v12, _script(_read_structure), file=_pair,
            noted=("written as version 12",
                   "geometry_hash: before version 13, it was pinned by its "
                   "file's bytes, not its geometry -- read as unpinned",
                   "structure_hash is not read",
                   "atom_index_map: before version 15, it stated no atom "
                   "index map"),
            read=((lambda met: met.answer.n_atoms, 2),)),
    "pair: version 6's held atoms, read as the frozen_atoms label": Row(
        _h2, _pair_v6, _script(_read_structure), file=_pair,
        noted=("frozen_atoms: before version 7",
               "read as the frozen_atoms label"),
        not_noted=("unknown key",),
        read=((lambda met: met.answer.regions.get("frozen_atoms"), [0]),)),
    "pair: version 6's held atoms, described from": Row(
        _h2, _pair_v6, _DESCRIBE, file=_pair,
        noted=("written as version 6",), not_noted=("unknown key",)),
    "pair: version 14's of a person, no atom map, read in the user order":
        Row(_h2, _pair_of(14), _script(_atom_map(
            lambda c: c.tree / __import__("support.road", fromlist=[
                "STRUCTURE"]).STRUCTURE)), file=_pair,
            noted=("atom_index_map: before version 15, it stated no atom "
                   "index map",),
            read=((lambda met: met.answer.listed_by, "user_index"),)),
    "pair: version 14's junction, no atom map, read by its order record":
        Row(_transport, _junction_v14, _script(_atom_map(
            lambda c: _junction(c).with_name(_junction(c).name.replace(
                ".molstruct.json", ".xyz")))), file=_junction,
            read=((lambda met: met.answer.listed_by, "engine_index"),)),
    "pair: 2802deaec's version 4, its vacuum, said and not read": Row(
        _h2, _older_pair("2802deaec-v4-molvac"), _script(_read_structure),
        file=_pair,
        noted=("vacuum: before version 5", "left out", "it held [5.0, 5.0, 5.0]",
               "set the vacuum on the Molbuilder tab's Cell page")),
    "pair: 2802deaec's version 4, its vacuum, refused by describe": Row(
        _h2, _older_pair("2802deaec-v4-molvac"),
        _script(_read_structure_acting("describe")), file=_pair,
        refused=("vacuum: before version 5", "what it holds is not known",
                 "set the vacuum on the Molbuilder tab's Cell page",
                 "describe the calculation again from it")),
    "pair: 5acbf6869's version 4, its vacuum null, nobody's choice, "
    "described from": Row(
        _h2, _older_pair("5acbf6869-v4-mol"),
        _script(_read_structure_acting("describe")), file=_pair,
        not_noted=("vacuum: before version 5",)),
    "pair: b4d31bf79's version 3, its periodicity before the axis kinds, "
    "read as them and described from": Row(
        _h2, _older_pair("b4d31bf79-v3-slab"),
        _script(_read_structure_acting("describe")), file=_pair,
        noted=("pbc: the axes' periodicity, before the axis kinds said it",
               "read as the axis kinds"),
        read=((lambda met: tuple(met.answer.axis_kind),
               ("periodic", "periodic", "isolated")),)),
    "pair: 5acbf6869's slab, its axis kinds null, its periodicity read "
    "as them": Row(
        _h2, _older_pair("5acbf6869-v4-slab"), _script(_read_structure),
        file=_pair,
        noted=("pbc: the axes' periodicity, before the axis kinds said it",
               "as molbuilder read it from 2026-07-04 to 2026-09-22"),
        read=((lambda met: tuple(met.answer.axis_kind),
               ("periodic", "periodic", "isolated")),)),
    "pair: 6b5ef6f62's version 6, no atom held, no label": Row(
        _h2, _older_pair("6b5ef6f62-v6-nofrozen"), _script(_read_structure),
        file=_pair,
        read=((lambda met: "frozen_atoms" in (met.answer.labels() or {}),
               False),)),
    "pair: 2.119.0's relaxation record, its run_state its output file's "
    "own ending, read as its file_ending": Row(
        _h2, _pair_relaxed_as_2_119, _script(_read_structure), file=_pair,
        noted=("read as its file_ending; the run's state not stated",),
        read=((lambda met: (met.answer.info["relaxation"]["file_ending"],
                            "run_state" in met.answer.info["relaxation"]),
               ("ended", False)),)),
    "pair: version 9's origin, retired, said and not read": Row(
        _h2, _pair_of(9, cell_origin=[0.0, 0.0, 0.0]),
        _script(_read_structure), file=_pair,
        noted=("cell_origin is not read", "the engine offset")),
    "pair: version 17's stating no geometry hash, refused": Row(
        _h2, _set_json(geometry_hash=None), _script(_read_structure),
        file=_pair,
        refused=("it states no geometry_hash, which every file since "
                 "version 13 states",)),
    "pair: a key it does not know, said": Row(
        _h2, _set_json(colour="red"), _script(_read_structure), file=_pair,
        noted=("unknown key 'colour'", "not read")),
    "pair: a key it does not know, refused by describe": Row(
        _h2, _set_json(colour="red"), _DESCRIBE, file=_pair,
        refused=("unknown key 'colour'",)),
    "pair: a later molbuilder's, read": Row(
        _h2, _set_json(schema_version=18), _script(_read_structure),
        file=_pair, noted=("version 18", *_LATER_READ)),
    "pair: a later molbuilder's, refused by describe": Row(
        _h2, _set_json(schema_version=18), _DESCRIBE, file=_pair,
        refused=("version 18", *_LATER)),

    # ---- the composition record (`engines/transport.md` § 3.1) ------- #
    "composition record: 2.9's, its citation left out, said by status":
        Row(_transport_device, _composed_2_9, _STATUS,
            noted=("citation: before version 2", "left out",
                   "describe a new transport calculation of the same "
                   "junction and run it")),
    "composition record: 2.9's, a reuse told what it cites, never a "
    "citation it does not state": Row(
        _transport_device, _composed_2_9, _script(_compared_as_a_reuse),
        read=((lambda met: "composed from None" in " ".join(met.answer),
               False),
              (lambda met: "the junction it cites was composed in "
                           "TranSIESTA's order" in " ".join(met.answer),
               True))),
    "composition record: 2.5.0's, its centring said, not read, by status":
        Row(_transport_device, _composed_2_5, _STATUS,
            noted=("centre_junction is not read",
                   "its stated origin kept, since 2.6.0", "it held false"),
            not_noted=("unknown key 'centre_junction'",)),
    "composition record: 2.9's, refused at prep": Row(
        _transport_device, _composed_2_9,
        _cli("jobset", "prep", "task", "--group", "2", "--bundle", "{calc}",
             "--target", "this"),
        refused=("citation", "describe a new transport calculation of the "
                 "same junction and run it")),
    "composition record: a later molbuilder's, read by status": Row(
        _transport_device, _set_json(schema="molbuilder/slot-provenance@3"),
        _STATUS, noted=("molbuilder/slot-provenance@3", *_LATER_READ)),
    "composition record: a later molbuilder's, refused at the device's "
    "launch": Row(
        _transport_device, _set_json(schema="molbuilder/slot-provenance@3"),
        _cli("jobset", "launch", "task", "--stage", "device", "--mode",
             "direct", "--dry-run", "--bundle", "{calc}"),
        refused=("molbuilder/slot-provenance@3", *_LATER)),

    # ---- the benchmark result (`bench/result.py`) -------------------- #
    "benchmark result: a key it does not know, said": Row(
        _h2_bench, _set_json(colour="red"), _script(_bench_result),
        noted=("unknown key 'colour'", "not read")),
    "benchmark result: a later molbuilder's, read": Row(
        _h2_bench, _set_json(schema="molbuilder/bench-result@2"),
        _script(_bench_result),
        noted=("molbuilder/bench-result@2", *_LATER_READ)),

    # ---- the vibration result (`engines/vibration.md` § 6.1) --------- #
    "vibration result: 2.70.0's (version 14), read by key": Row(
        _co2, _result_of(14, "2.70.0", without=_RESULT_SINCE_15),
        _script(_read_result), file=_run_file("CO2.spectra.json"),
        noted=("written as version 14",
               "every derived value worked out again by today's rule",
               "not stated before version 17: hessian_eh_per_bohr2"),
        not_noted=("not stated before version 15",)),
    "vibration result: 2.55.1's (version 13), read by key": Row(
        _co2, _result_of(13, "2.55.1", without=_RESULT_SINCE_15),
        _script(_read_result), file=_run_file("CO2.spectra.json"),
        noted=("written as version 13",),
        not_noted=("not stated before version 13",)),
    "vibration result: 2.31.0's (version 9), its atom map read as 2.32.0 "
    "read it": Row(
        _co2, _result_of(9, "2.31.0", without=(
            *_RESULT_SINCE_15, "atom_index_map", "partial_charges",
            "optical", "modes[].dipole_derivative_d_per_ang_amu12")),
        _script(_read_result), file=_run_file("CO2.spectra.json"),
        noted=("atom_index_map: before version 10",
               "read as listed by user index, as 2.32.0's reader made it",
               "not stated before version 11: partial_charges",
               "not stated before version 13: optical"),
        read=((lambda met: met.answer.atom_index_map["atoms_listed_by"],
               "user_index"),)),
    "vibration result: 2.31.0's (version 9), atom-index answering as its "
    "reader": Row(
        _co2, _RESULT_2_31, _script(_atom_index_map),
        file=_run_file("CO2.spectra.json"),
        noted=("atom_index_map: before version 10",),
        read=((lambda met: met.answer.listed_by, "user_index"),
              (lambda met: met.answer.said.startswith(
                  "written before 2.32.0: its engine index is its stages' "
                  "deck's, which no run of ours answers here -- "),
               True))),
    "vibration result: 2.31.0's in a run that keeps its deck, atom-index "
    "taking its engine index from the deck": Row(
        _co2_run_with_its_deck, _RESULT_2_31, _script(_atom_index_map),
        noted=("atom_index_map: before version 10",),
        read=((lambda met: met.answer.listed_by, "user_index"),
              (lambda met: met.answer.engine, (0, 1, 2)))),
    "vibration result: version 8, below its floor, refused": Row(
        _co2, _result_of(8, "2.13.0"), _script(_read_result),
        file=_run_file("CO2.spectra.json"),
        refused=("written by molbuilder 2.13.0", "before version 9",
                 "when this file took its present layout and names",
                 "run the vibration again")),
    "vibration result: 2.92.0's, its degenerate sets worked out": Row(
        _co2, _result_of(18, "2.92.0", without=_SINCE_19),
        _script(_read_result), file=_run_file("CO2.spectra.json"),
        noted=("written as version 18",
               "it stated no degenerate sets -- worked out from its modes "
               "and structure",
               "not stated before version 19: "
               "modes[].polarizability_derivative_ang2_per_amu12"),
        read=((lambda met: [list(x["modes"])
                            for x in met.answer.degenerate_sets],
               [[1, 2]]),)),
    "vibration result: 2.91.0's activity by the widest gap, worked out "
    "again": Row(
        _co2, _activity_by_the_widest_gap, _script(_read_result),
        file=_run_file("CO2.spectra.json"),
        noted=("its activity verdicts followed the widest-gap rule",
               "every derived value worked out again by today's rule",
               "read as the force-constant step"),
        read=((lambda met: met.answer.optical["step"]["rule"],
               "force_constant_step"),)),
    "vibration result: 2.89.0's, before its force constants, said": Row(
        _co2, _result_of(16, "2.89.0", without=(
            *_SINCE_19, "optical.step", "hessian_eh_per_bohr2")),
        _script(_read_result), file=_run_file("CO2.spectra.json"),
        noted=("not stated before version 17: hessian_eh_per_bohr2",),
        not_noted=("a PySCF mode's probe",)),
    "vibration result: 2.119.0's, of a run stopped in its optical calls, "
    "read": Row(
        _co2, _stopped_in_its_optical_calls, _script(_read_result),
        file=_run_file("CO2.spectra.json"),
        noted=("optical.reference is not read",
               "optical.modes[].plus is not read",
               "optical.modes[].minus is not read")),
    "vibration result: 2.119.0's relaxation record, its run_state its "
    "output file's own ending, read as its file_ending": Row(
        _co2, _relaxation_ending_as_run_state, _script(_read_result),
        file=_run_file("CO2.spectra.json"),
        noted=("read as its file_ending",)),
    "vibration result: version 19's stating no force constants, refused":
        Row(_co2, _set_json(hessian_eh_per_bohr2=None),
            _script(_read_result), file=_run_file("CO2.spectra.json"),
            refused=("it states no hessian_eh_per_bohr2, which every file "
                     "since version 17 states",)),
    "vibration result: a key it does not know, said": Row(
        _co2, _set_json(colour="red"), _script(_read_result),
        file=_run_file("CO2.spectra.json"),
        noted=("unknown key 'colour'", "not read")),
    "vibration result: a later molbuilder's, read": Row(
        _co2, _set_json(schema_version=20), _script(_read_result),
        file=_run_file("CO2.spectra.json"),
        noted=("version 20", *_LATER_READ)),

    # ---- the data files (`model/datafiles.md` § 3a) ------------------ #
    "vibration data: 2.70.0's, below the floor, refused": Row(
        _co2_written(by="2.70.0"), None,
        _script(_read_with("read_spectra_data")),
        file=_run_file("CO2.spectra.nc"),
        refused=("written by molbuilder 2.70.0", "2.72.3",
                 "run the vibration again")),
    "vibration data: 2.70.0's, below the floor, refused by atom-index as by "
    "its reader": Row(
        _co2_written(by="2.70.0"), None, _script(_atom_index_map),
        file=_run_file("CO2.spectra.nc"),
        refused=("written by molbuilder 2.70.0", "2.72.3",
                 "run the vibration again")),
    "vibration data: a later molbuilder's, read": Row(
        _co2_written(schema="molbuilder/spectra-data@16"), None,
        _script(_read_with("read_spectra_data")),
        file=_run_file("CO2.spectra.nc"),
        noted=("molbuilder/spectra-data@16", *_LATER_READ)),
    "optical calls: 2.70.0's, below the floor, refused": Row(
        _co2_optical_written(by="2.70.0"), None,
        _script(_read_with("read_optical_data")),
        file=_run_file("CO2.optical.nc"),
        refused=("written by molbuilder 2.70.0", "2.72.3",
                 "run the vibration again")),
    "optical calls: 2.109.2's, before the HOMO-LUMO gap, read": Row(
        _co2_optical_written(by="2.109.2", without_gap=True), None,
        _script(_read_with("read_optical_data")),
        file=_run_file("CO2.optical.nc"),
        noted=("not stated before molbuilder 2.110.0",
               "/frames/homo_lumo_gap_ev"),
        read=((lambda met: all(f["homo_lumo_gap_ev"] is None
                               for f in met.answer["frames"]), True),)),
    "optical calls: 2.119.0's, each frame's state stated, said and not "
    "read": Row(
        _co2, _older_optical, _script(_read_with("read_optical_data")),
        file=_run_file("CO2.optical.nc"),
        noted=("/frames/state is not read", "finished"),
        read=((lambda met: any("state" in f
                               for f in met.answer["frames"]), False),)),
    "optical calls: a later molbuilder's, read": Row(
        _co2_optical_written(schema="molbuilder/optical-data@7"), None,
        _script(_read_with("read_optical_data")),
        file=_run_file("CO2.optical.nc"),
        noted=("molbuilder/optical-data@7", *_LATER_READ)),
    "Raman view: 2.92.0's (version 5), its share the default": Row(
        _raman_view(by="2.92.0", schema="molbuilder/raman-view@5",
                    without_share=True), None,
        _script(_read_with("read_raman_data")),
        noted=("written as molbuilder/raman-view@5",
               "its verdict was cut at the default share",
               "read as a ten-thousandth"),
        read=((lambda met: met.answer["cut"]["share"], 1e-4),)),
    "Raman view: version 4, below its floor, refused": Row(
        _raman_view(schema="molbuilder/raman-view@4"), None,
        _script(_read_with("read_raman_data")),
        refused=("before version 5", "export the view again")),
    "Raman view: a later molbuilder's, read": Row(
        _raman_view(schema="molbuilder/raman-view@7"), None,
        _script(_read_with("read_raman_data")),
        noted=("molbuilder/raman-view@7", *_LATER_READ)),
})

def _task_2_26_card_restart(case: Case) -> None:
    """2.26.4's description, its calculation's run card restarting clean."""
    _task_2_26(case)

    def edit(task):
        task.setdefault("execution", {})["restart"] = "clean"
    _json_edit(case.calc / "task.json", edit)


def _task_2_26_beside_its_template(case: Case) -> None:
    """2.26.4's description beside its template as that release wrote it:
    the wall slack the person chose in the template, its run card stating
    the ranks and threads."""
    _task_2_26(case)
    _template_2_26(case.calc / "H2.template.toml")


def _task_2_26_vibration_card(case: Case) -> None:
    """2.26.4's PySCF vibration, its calculation's run card restarting clean
    and fitting no density -- 2.26.4's own preflight took both there."""
    _task_2_26(case)

    def edit(task):
        task.setdefault("execution", {}).update(restart="clean",
                                                density_fit=False)
    _json_edit(case.calc / "task.json", edit)


def _task_2_26_restart(case: Case) -> None:
    """2.26.0's description, its first stage's run card restarting clean."""
    _task_2_26(case)

    def edit(task):
        task["stages"][0].setdefault("execution", {})["restart"] = "clean"
    _json_edit(case.calc / "task.json", edit)


#: THE ROWS WHOSE FILE IS NOT THE CASE'S OWN, made whole by the row's own
#: shape: the description of 2.26.0 moves its job request into it.
_WHOLE_CASE = {
    "description: 2.26.0's stage card restart, read as its override":
        _task_2_26_restart,
    "description: 2.26.4's, its calculation card's restart read as every "
    "stage's override": _task_2_26_card_restart,
    "description: 2.26.4's, its job request proposed by Task setup from "
    "its own run cards and the template's chosen wall slack":
        _task_2_26_beside_its_template,
    "description: 2.26.4's PySCF vibration, its calculation card's restart "
    "on no stage that does not read it": _task_2_26_vibration_card,
    "description: 2.26.0's, a door that needs its job request refused "
    "naming Task setup's Save": _task_2_26,
    "description: a stage's optical cutoff in Ry beside 2.100.0's "
    "template, read in eV": _co2_override_in_ry,
    "description: 2.26.0's, how it runs inside it, read without it":
        _task_2_26,
}


@pytest.mark.parametrize("row", list(_ROWS))
def test_a_file_is_read_by_key_and_acted_on_by_what_it_holds(
        row, tmp_path, monkeypatch, capsys):
    """`execution/job-contracts.md` § 6.1b: each family's file, written by
    the road and then given the shape an older or a later release wrote it
    in, met at a door a person uses -- read, its version and its keys said
    beside what was read (a key absent said missing, a key whose meaning
    changed read by its row, a key not known said by name), or, acting,
    refused for what acting needs and the file does not hold; below a
    result's floor, refused with its way on.  The value a row reads is the
    contract's: Ry read as eV, a 0 broadening as not set, held atoms as the
    label, sets and verdicts worked out by today's rules."""
    from dataclasses import replace
    spec = _ROWS[row]
    case = spec.make(tmp_path, monkeypatch)
    if spec.file is not None:
        case = replace(case, file=spec.file(case))
    if row in _WHOLE_CASE:
        _WHOLE_CASE[row](case)
    elif spec.made is not None:
        assert case.file.exists(), case.file
        spec.made(case.file)
    before = (case.file.read_bytes() if case.file.exists() else None)
    met = spec.door(case, capsys)
    noted = met.noted()
    if spec.refused is not None:
        assert met.refused, (met.said, noted)
        for w in spec.refused:
            assert w in met.refused, (w, met.refused)
        for w in spec.once:
            assert met.refused.count(w) == 1, (w, met.refused)
        if before is not None:
            assert case.file.read_bytes() == before
        return
    assert not met.refused, (met.refused, noted)
    for w in spec.noted:
        assert w in noted, (w, noted)
    for w in spec.not_noted:
        assert w not in noted, (w, noted)
    for value, want in spec.read or ():
        assert value(met) == want, (value(met), want)


#: A DESCRIPTION WRITTEN TODAY, edited as Task setup's editor lets a
#: person edit it into the shape an older release wrote -- the road that
#: makes it, the edit, and the words of the refusal 2.107.0 gave it.
_WRITTEN_TODAY_EDITED = {
    "a second voltage, no low-bias switch": (
        _transport_described,
        lambda d: (d["bias"].update(voltages_v=[0.0, 0.2]),
                   d["bias"].pop("low_bias_approximation", None)),
        "Several voltages: choose yes or no"),
    "no voltages": (
        _transport_described, lambda d: d.pop("bias"),
        "states its voltages -- [0.0] for a single bias"),
    "no calculation": (
        _h2, lambda d: d.pop("calculation"),
        "missing required key 'calculation'"),
    "a stage switched off": (
        _h2, lambda d: d["stages"][-1].update(enabled=False),
        "unknown key 'enabled'"),
    "a run card in a stage": (
        _h2, lambda d: d["stages"][0].update(execution={"mpi_np": 8}),
        "unknown key 'execution'"),
}


@pytest.mark.parametrize("row", list(_WRITTEN_TODAY_EDITED))
def test_a_description_written_today_is_never_read_as_an_older_one(
        row, tmp_path, monkeypatch):
    """§ 6.1b, *A file that states no writer is dated by its family's
    declaration*, and each older reading's row dated by the release since
    which no description holds that shape (the user, 2026-12-12: *"we
    should not have changed new code behavior/default/values just because
    we tried to accommodate old ones"*): a description written today -- its
    writer stated, as Task setup's editor holds it -- edited by a person
    into an older release's shape is refused at Save as it always was,
    never read as an older file.  THE SILENT FAILURE (2.108.0): a second
    voltage typed with no switch read as a self-consistent sweep, and said
    to predate 2026-10-08."""
    from molbuilder import persist
    from molbuilder.task import from_text
    make, edit, words = _WRITTEN_TODAY_EDITED[row]
    case = make(tmp_path, monkeypatch)
    held = json.loads((case.calc / "task.json").read_text())
    assert held.get(persist.WRITTEN_BY), held
    edit(held)
    with persist.notes() as said, persist.acting("describe"):
        with pytest.raises(ValueError) as refused:
            from_text(json.dumps(held))
    assert words in str(refused.value), str(refused.value)
    assert not [n for n in said if " before " in n], said


def test_a_job_file_written_before_sequences_is_read_as_no_sequence(tmp_path):
    """§ 6.1b, *A key added*: a job's address as molbuilder 2.10-2.25 wrote
    it (`git show 99f91c58d^:molbuilder/joblist.py`: no ``sequence``, no
    writer) is read as no sequence of groups, said -- never a file that
    does not read, which `molbuilder jobs status` would list and never
    drop.  THE SILENT FAILURE (this release's first draft): the absence
    dated by a release no such file can be dated before, the file
    refused."""
    from molbuilder import joblist, persist
    path = tmp_path / "host-123.json"
    path.write_text(json.dumps({
        "schema": "molbuilder/job@1", "id": "host-123", "how": "here",
        "host": "host", "calculation": str(tmp_path / "H2"),
        "members": {"coarse": {"run": "01_coarse/run-0"}},
        "launched_at": "2026-10-20T10:00:00Z", "background": True,
        "pid": 123, "started": "1000"}))
    with persist.notes() as said:
        job = joblist.read(path)
    assert job.sequence is None and job.members == {
        "coarse": {"run": "01_coarse/run-0"}}, job
    assert any("sequence: not stated" in n for n in said), said


#: A RECORD THAT DOES NOT READ, at each reader the one door reads it by --
#: what makes it (a file of another schema), and the reader's refusal as
#: words.
def _refused_words(read):
    try:
        got = read()
    except ValueError as exc:
        return str(exc)
    return got


_RECORDS_REFUSED = {
    "a job's address": ("host-1.json", lambda p: _refused_words(
        lambda: __import__("molbuilder.joblist", fromlist=["read"]).read(p))),
    "a run's points index": ("H2.points.json", lambda p: _refused_words(
        lambda: __import__("molbuilder.runpoints",
                           fromlist=["read_index"]).read_index(p))),
    "a sequence's launch record": ("seq.launch.json", lambda p: _refused_words(
        lambda: __import__("molbuilder.jobset.sequence",
                           fromlist=["read_record"]).read_record(p))),
    "a run's notification record": ("notified.json", lambda p: _refused_words(
        lambda: __import__("molbuilder.runrecord", fromlist=[
            "read_notified_file"]).read_notified_file(p))),
    "a run's launch record": ("run.json", lambda p: _refused_words(
        lambda: __import__("molbuilder.runrecord", fromlist=[
            "launch_record"]).launch_record(p.parent))),
    "a folder's record": ("calcdir.json", lambda p: __import__(
        "molbuilder.calcdirs", fromlist=["unread"]).unread(p.parent)),
}


@pytest.mark.parametrize("row", list(_RECORDS_REFUSED))
def test_a_record_that_does_not_read_is_named_once(row, tmp_path):
    """§ 6.1b, *Whose file a note is* (`persist.named_once`): a record that
    does not read -- a file of another schema -- is refused naming it once,
    its reader's words around its family's.  THE SILENT FAILURE (this
    release's first draft): the file's path, then its label, in one
    sentence."""
    name, refusal = _RECORDS_REFUSED[row]
    path = tmp_path / name
    path.write_text(json.dumps({"schema": "molbuilder/task@2"}))
    said = refusal(path)
    assert isinstance(said, str) and "a file of another schema" in said, said
    assert said.count(name) == 1, said


def test_a_description_saved_on_task_setup_is_read_in_the_unit_it_was_saved_in(
        tmp_path, monkeypatch):
    """§ 6.1b, *Every file states the molbuilder that wrote it*: a stage's
    optical cutoff an older description held in Ry is read in eV -- the
    description dated by its template, the two written together -- and Task
    setup's Save writes it current, stating its writer, so it is read again
    as the eV it now holds.  The road's carried CO2 as 2.100.0 described it,
    its folder read as the page reads it and saved as the page sends it.
    THE SILENT FAILURE: every Save multiplying the cutoff by 13.6 -- the
    description written in eV beside a template still of 2.100.0, read again
    as Ry."""
    from support.road import folder_answer
    from molbuilder.task import of
    case = _co2(tmp_path, monkeypatch)
    _co2_override_in_ry(case)
    client = served()
    answer = folder_answer(client, case.calc)
    held = answer["description"]["stages"][0]["overrides"]
    assert held["optical_energy_max"] == _approx(3.0 * RY_EV), held
    got = client.post("/api/task-setup/save", json={
        "dest": str(case.calc), "text": json.dumps(answer["description"]),
        "request_text": json.dumps(answer["request"]),
        "read_as": answer["read_as"]})
    assert got.status_code == 200, got.get_json()
    saved = of(case.calc).stages[0].overrides
    assert saved["optical_energy_max"] == _approx(3.0 * RY_EV), saved


def test_a_calculation_described_before_its_job_request_is_saved_and_prepared(
        tmp_path, monkeypatch, capsys):
    """§ 6.1b, *Read, under a former name or at its place now*, and
    `execution/job-request.md` § 8: a calculation molbuilder 2.26.4
    described -- its description holding how it runs, its template the
    run settings that release wrote and the wall slack the person chose --
    opens on Task setup with its job request proposed from what it held;
    Save writes it, the template's run settings said, never refused; prep
    then prepares it.  THE SILENT FAILURES: the person's ranks and threads
    lost to a fresh job request; Save refused over run settings the
    template held at their defaults, its only way on a hand edit."""
    from support.road import folder_answer
    case = _h2(tmp_path, monkeypatch)
    _task_2_26_beside_its_template(case)
    client = served()
    answer = folder_answer(client, case.calc)
    proposed = answer["proposed"]["request"]
    got = client.post("/api/task-setup/save", json={
        "dest": str(case.calc), "text": json.dumps(answer["description"]),
        "request_text": proposed, "read_as": answer["read_as"]})
    assert got.status_code == 200, got.get_json()
    request = json.loads((case.calc / "job-request.json").read_text())
    assert request["execution"]["wall_slack"] == 900, request
    assert request["execution"]["mpi_np"] == 2, request
    met = _PREP(case, capsys)
    assert not met.refused, (met.refused, met.noted())
    assert "item.wall_slack is not read" in met.noted(), met.noted()


def test_a_mend_never_writes_over_a_machine_record_of_another_version(
        tmp_path, monkeypatch):
    """§ 6.1b, *Writing stays strict*: a dispatch that finds the manager's
    `run` broken remembers it in this machine's record -- only a record of
    this molbuilder's version; one 2.10.0 wrote is read by key and left as
    it is, the measurement made again.  THE SILENT FAILURE: the older record
    written over as today's, its absent queues an empty list."""
    from molbuilder.envs.builds import remember_manager_run
    case = _h2(tmp_path, monkeypatch)
    path = _machine(case)
    _environment_2_10(path)
    before = path.read_bytes()
    assert remember_manager_run("conda", False) is None
    assert path.read_bytes() == before


def test_a_run_record_a_later_molbuilder_wrote_is_said_and_refused_acting(
        tmp_path):
    """§ 6.1b: a key the reader does not know at all -- a later molbuilder's
    -- is said and not read when reading, and refused at acting; the frozen
    run record of a later release holds one at the same version.  A run
    launched before 2.54.0 states the start it retried (`retry_of`), said and
    not read.  THE SILENT FAILURE: a later molbuilder's run acted on with
    nothing said."""
    from molbuilder import persist
    from molbuilder.runrecord import launch_record
    run = tmp_path / "H2" / "01_coarse" / "run-0"
    run.mkdir(parents=True)
    body = {"schema": "molbuilder/run-launch@1", "mode": "direct",
            "command": ["sh", "x.sh"], "job_id": None,
            "launched_at": "2026-12-01T00:00:00Z", "continued_from": None,
            "placed_on": None, "scheduler": None, "sequence": None,
            "ended": None}
    (run / "run.json").write_text(json.dumps({**body, "retry_of": None,
                                              "a_later_key": 1}))
    with persist.notes() as said:
        assert launch_record(run)["mode"] == "direct"
    joined = " | ".join(said)
    assert "run-0/run.json" in joined and "a_later_key" in joined, said
    assert "retry_of" not in joined, said
    with pytest.raises(persist.ActingRefused, match="a_later_key"):
        with persist.acting("launch"):
            launch_record(run)


def _transport_data_2_80(path: Path) -> None:
    """A frame set's transport data file as molbuilder 2.80.0 laid it
    (`transport-data@13`, its `frame_average.ROWS` placed by its
    `datafile._home`): the junction's group holding each frame's weight and
    the set's rows as variables -- the junction's numbers of no dimension,
    each frame's along ``frame``, every row as written in ``frame_rows`` --
    a row the set states its value, the rest their fill; the set's words on
    the root -- and the summary's group, into which that writer copied
    every variable over ``frame`` (its `datafile._write_groups`).  Only what
    the reader is asked here is laid: the file's own facts, the junction's
    group and the summary's frame rows."""
    import netCDF4
    import numpy as np
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.setncatts({
            "title": "the transport calculation T",
            "schema": "molbuilder/transport-data@13",
            "molbuilder_version": "2.80.0", "label": "T",
            "sampling_rule": "gauss-hermite",
            "structure_rows": json.dumps(
                [{"name": "temperature_k", "value": 300.0, "unit": "K"}])})
        g = ds.createGroup("structure")
        g.setncattr("title", "the junction")
        g.createDimension("frame", 3)
        g.createVariable("frame", "i4", ("frame",))[:] = [0, 1, 2]
        g.createVariable("weight", "f8", ("frame",),
                         fill_value=np.nan)[:] = [2 / 3, 1 / 6, 1 / 6]
        for name in ("displacement_ang", "max_atom_displacement_ang",
                     "q_amu12_ang", "node_sigma"):
            g.createVariable(name, "f8", ("frame",), fill_value=np.nan)
        for name in ("mode_index_1based", "frequency_cm1", "temperature_k",
                     "mean_quanta", "zero_point_amplitude_amu12_ang",
                     "max_displacement_ang", "sigma_amu12_ang",
                     "sampling_nodes"):
            g.createVariable(name, "f8", (), fill_value=np.nan)
        g["temperature_k"][...] = 300.0
        g["q_amu12_ang"][:] = [0.0, 0.3, -0.3]
        rows = g.createVariable("frame_rows", str, ("frame",))
        rows.setncattr("content", "json")
        for f in range(3):
            rows[f] = json.dumps([{"name": "weight", "value": 1 / 3}])
        summary = ds.createGroup("summary")
        summary.setncattr("title", "across the points")
        summary.createDimension("frame", 3)
        summary.createVariable("frame", "i4", ("frame",))[:] = [0, 1, 2]
        summary.createVariable("weight", "f8", ("frame",),
                               fill_value=np.nan)[:] = [2 / 3, 1 / 6, 1 / 6]
        for name in ("displacement_ang", "max_atom_displacement_ang",
                     "q_amu12_ang", "node_sigma"):
            summary.createVariable(name, "f8", ("frame",), fill_value=np.nan)
        summary["q_amu12_ang"][:] = [0.0, 0.3, -0.3]
        rows = summary.createVariable("frame_rows", str, ("frame",))
        rows.setncattr("content", "json")
        for f in range(3):
            rows[f] = json.dumps([{"name": "weight", "value": 1 / 3}])


#: WHAT 2.80.0 KEPT OF A FRAME SET BESIDE ITS FRAMES, which 2.81.0 left to
#: the junction's own record -- the variables, then the root's words.
_FRAME_ROWS_BEFORE_14 = (
    "mode_index_1based", "frequency_cm1", "temperature_k", "mean_quanta",
    "zero_point_amplitude_amu12_ang", "max_displacement_ang",
    "sigma_amu12_ang", "sampling_nodes", "displacement_ang",
    "max_atom_displacement_ang", "q_amu12_ang", "node_sigma", "frame_rows")
_FRAME_WORDS_BEFORE_14 = ("sampling_rule", "structure_rows")


def test_a_transport_data_file_before_14_says_its_frame_rows_and_hands_none_back(
        tmp_path):
    """§ 6.1b, *Said, not read*: a transport data file 2.80.0 wrote keeps a
    frame set's rows beside its frames, which every file since leaves to
    the junction's ``structure_json`` (`postprocess.frame_rows`).  Read
    back whole (`transport.datafile.read_data_file`), each row the set
    stated is said with what it held, one holding only its fill -- the set
    stating none -- taken out unsaid, and none of them handed back, the
    summary's copies as the junction's; each frame's weight, which the file
    still holds, read.  THE SILENT FAILURE: the file handed back with the
    rows no reader reads, nothing said -- the summary's copies so to
    2.108.0."""
    from molbuilder import persist
    from molbuilder.transport.datafile import read_data_file
    path = tmp_path / "T.transport.nc"
    _transport_data_2_80(path)
    with persist.notes() as said:
        got = read_data_file(path)
    joined = " | ".join(said)
    for words in ("/structure/temperature_k is not read", "it held 300.0",
                  "/structure/q_amu12_ang is not read",
                  "it held [0.0, 0.3, -0.3]",
                  "/structure/frame_rows is not read",
                  "attribute sampling_rule is not read",
                  "attribute structure_rows is not read",
                  "read there (postprocess.frame_rows)",
                  "/summary/q_amu12_ang is not read",
                  "/summary/frame_rows is not read"):
        assert words in joined, (words, said)
    for unstated in ("frequency_cm1", "node_sigma", "displacement_ang"):
        assert f"/structure/{unstated} " not in joined, (unstated, said)
    junction = got["groups"]["structure"]["variables"]
    for name in _FRAME_ROWS_BEFORE_14:
        assert name not in junction, (name, sorted(junction))
    across = got["groups"]["summary"]["variables"]
    for name in ("displacement_ang", "max_atom_displacement_ang",
                 "q_amu12_ang", "node_sigma", "frame_rows"):
        assert name not in across, (name, sorted(across))
    for name in _FRAME_WORDS_BEFORE_14:
        assert name not in got["attrs"], (name, sorted(got["attrs"]))
    assert junction["weight"]["data"].tolist() == pytest.approx(
        [2 / 3, 1 / 6, 1 / 6])


def test_a_later_data_file_read_whole_says_it_hands_back_what_it_does_not_know(
        tmp_path):
    """§ 6.1b, *Reading*: a data file a later molbuilder wrote, read back
    whole (`ncdata.read_file`, a script's `postprocess.read_transport_data`)
    hands what this molbuilder does not know back as written -- and says
    so, never *not read* of what it hands over.  THE SILENT FAILURE: the
    note saying a key is not read beside that key handed back."""
    import netCDF4
    from molbuilder import persist
    from molbuilder.transport.datafile import read_data_file
    path = tmp_path / "T.transport.nc"
    _transport_data_2_80(path)
    with netCDF4.Dataset(path, "a") as ds:
        ds.setncattr("schema", "molbuilder/transport-data@16")
        ds.setncattr("molbuilder_version", "2.200.0")
        ds["structure"].createVariable("a_later_variable", "f8", ())[...] = 1.0
    with persist.notes() as said:
        got = read_data_file(path)
    joined = " | ".join(said)
    assert "written by a later molbuilder" in joined, said
    assert "handed back as written" in joined, said
    assert "are not read" not in joined, said
    assert "a_later_variable" in got["groups"]["structure"]["variables"]


# --------------------------------------------------------------------- #
#  The page: each note shown once, unless the asker shows them itself    #
# --------------------------------------------------------------------- #

def test_a_pages_notes_are_on_its_answer_and_shown_once(
        app_at, tmp_path, monkeypatch):
    """§ 6.1b, *For developers*: the one reader of a server's answer
    (`lib/server.js`) puts the notes the server said -- its
    ``X-Molbuilder-Said``, a JSON list -- on every answer as ``said``, and
    shows each once in the page's notifications; an asker that shows them
    itself (``ownSaid``, the Export bar) is handed those no answer before
    it on the page gave, unshown, each counted shown from then on.  The answer
    is the app's own: Task setup's folder of the road's H2 whose template a
    later molbuilder wrote.  THE SILENT FAILURE: a page that read a file of
    another version showing nothing of it, or the same note at every poll."""
    from support.node_esm import run_node, served
    case = _h2(tmp_path, monkeypatch)
    _toml_set(case.calc / "H2.template.toml", None, "schema",
              '"molbuilder/template@4"')
    url = f"/api/task-setup/folder?dir={case.calc}"
    snippet = f"""
        const {{ ask }} = await import({json.dumps((LIB / "server.js").as_uri())});
        const shown = [];
        const show = molbuilder.notify.show;
        molbuilder.notify.show = (o) => {{ shown.push(o.message); return show(o); }};
        const own = await ask({json.dumps(url)}, {{ ownSaid: true }});
        const after_own = shown.length;
        const first = await ask({json.dumps(url)});
        const again = await ask({json.dumps(url)});
        const own_again = await ask({json.dumps(url)}, {{ ownSaid: true }});
        console.log(JSON.stringify({{ own: own.said, first: first.said,
                                      again: again.said, own_again: own_again.said,
                                      after_own, shown }}));
    """
    got = run_node([LIB / "app-notifications.js"], snippet,
                   globals_js=served(app_at))
    # THE NOTIFICATIONS FIRST, on another page: what they showed is never
    # handed to the asker that shows its own.
    shown_first = run_node([LIB / "app-notifications.js"], f"""
        const {{ ask }} = await import({json.dumps((LIB / "server.js").as_uri())});
        const first = await ask({json.dumps(url)});
        const own = await ask({json.dumps(url)}, {{ ownSaid: true }});
        console.log(JSON.stringify({{ first: first.said, own: own.said }}));
    """, globals_js=served(app_at))
    noted = [n for n in got.get("first") or ()
             if "molbuilder/template@4" in n]
    assert noted and all(_LATER_READ[0] in n for n in noted), got
    # WHOSE FILE IT IS, by its path from the projects tree down
    # (`persist.file_label`): two calculations' notes differ -- two
    # projects' calculations of one name among them -- and each says whose
    # it is.
    whose = (case.calc / "H2.template.toml").relative_to(case.tree)
    assert all(n.startswith(whose.as_posix()) for n in noted), got
    assert got.get("own") == got.get("first") == got.get("again"), got
    assert got["after_own"] == 0, got
    # A NOTE IS SHOWN ONCE FOR THE PAGE, wherever it is shown: those handed
    # to the asker that shows them itself the notifications never show --
    # and that asker is handed them each time it asks, its line replaced by
    # each answer (the Export bar's own sentence, export after export).
    assert got["shown"] == [], got
    assert got["own_again"] == got["own"], got
    assert shown_first["first"] and shown_first["own"] == [], shown_first


def test_a_note_the_person_cleared_is_not_shown_again_in_this_browser(
        app_at, tmp_path, monkeypatch):
    """`notifications.md` § 3, `ui-contract.md` § 12 (the user, 2026-12-18,
    on Sol: *"i already cleared them and they keeps coming back"*): a note of
    what the server read that the person cleared -- *Clear all* among the
    ways -- the notification bar shows in this browser never again, after the
    browser closes too; one not cleared comes back on each page; the answers
    still carry every note, and the Export bar's line is handed none an
    earlier answer on its page gave, cleared or not.  The answers are the
    app's own: Task setup's folders of two calculations whose templates a
    later molbuilder wrote, asked on Task setup as the app serves it, page
    after page of one browser -- the reader and the bar loaded afresh, the
    browser closed and opened between (its tabs' session gone, what lasts
    kept).  THE SILENT FAILURE: the same notes back on every page the person
    opens, however often cleared -- or, cleared, back on the Export line."""
    from support.node_esm import run_node, served, served_page
    from support.road import described
    case = _h2(tmp_path, monkeypatch)
    other = described(case.tree, name="H2b")
    for calc, name in ((case.calc, "H2"), (other, "H2b")):
        _toml_set(calc / f"{name}.template.toml", None, "schema",
                  '"molbuilder/template@4"')
    urls = [f"/api/task-setup/folder?dir={c}" for c in (case.calc, other)]
    page, classic = served_page(app_at, "/task-setup")
    bar = LIB / "app-notifications.js"
    snippet = f"""
        const rows = () => Array.from(document.querySelectorAll(
            '.app-notification .app-notification__msg'), (e) => e.textContent);
        const urls = {json.dumps(urls)};
        const bar = (await import("node:fs")).readFileSync({json.dumps(str(bar))}, "utf8");
        let ask = null;
        const open = async (n) => {{
            sessionStorage.clear();
            document.getElementById("app-notifications").textContent = "";
            // A PAGE'S OWN BAR: the classic script run again, as each page
            // runs it -- Node loads a classic file once, however it is named.
            (0, eval)(bar);
            ({{ ask }} = await import({json.dumps((LIB / "server.js").as_uri())} + "?page=" + n));
            const said = [];
            for (const u of urls) said.push(...(await ask(u)).said);
            return said;
        }};
        const said1 = await open(1);
        const shown1 = rows();
        const said2 = await open(2);
        const shown2 = rows();
        // ...ITS CLEAR ALL, where the page shows the rows to clear.
        document.querySelector('.app-notification__clear-all')?.click();
        const cleared = rows();
        const said3 = await open(3);
        const shown3 = rows();
        const handed = (await ask(urls[0], {{ ownSaid: true }})).said;
        console.log(JSON.stringify({{ said1, shown1, said2, shown2, cleared,
                                      said3, shown3, handed }}));
    """
    got = run_node([*classic], snippet, globals_js=served(app_at),
                   dom=page, storage=True)
    noted = [n for n in got["said1"] if "molbuilder/template@4" in n]
    assert len(noted) == 2, got
    # EACH NOTE ONE ROW, once a page.
    assert sorted(got["shown1"]) == sorted(noted), got
    # NOT CLEARED: back on the next page, the browser closed between.
    assert sorted(got["shown2"]) == sorted(noted), got
    assert got["cleared"] == [], got
    # CLEARED: the answers still say it; the bar shows it no more, after the
    # browser closes too, and the Export line is not handed it.
    assert got["said3"] == got["said1"], got
    assert got["shown3"] == [], got
    assert got["handed"] == [], got


def test_a_scratch_copy_says_no_note_of_itself(tmp_path, monkeypatch):
    """`job-contracts.md` § 6.1b (the user's browser walk, 2026-12-16: the
    Transport tab, extending a calculation an older molbuilder finished,
    said a notice naming `.molbuilder-plan-…/lowbias/lowbias.template.toml`
    beside the same notice of the person's own template): a copy molbuilder
    writes into a hidden scratch folder of its own and reads once -- an
    extension's plan alone (`transport.describe`) -- says no note of
    itself (`persist.unsaid`); the file it was copied from says its own.
    The calculation is the road's H2, its template stamped as 2.100.0
    stamped it, the copy beside it in the tree as the plan's is.  THE SILENT FAILURE: a
    notice naming a folder the person never sees, repeating one about
    their file."""
    import shutil
    from molbuilder import persist
    from molbuilder.calculation import open as open_calculation
    case = _h2(tmp_path, monkeypatch)
    template = next(case.calc.glob("*.template.toml"))
    _toml_set(template, None, "schema", '"molbuilder/template@2"')
    scratch = case.tree / ".molbuilder-plan-test"
    shutil.copytree(case.calc, scratch / case.calc.name)
    with persist.notes() as said:
        open_calculation(case.calc)
        with persist.unsaid(scratch):
            open_calculation(scratch / case.calc.name)
    assert [n for n in said if template.name in n and "template@2" in n], said
    assert not [n for n in said if scratch.name in n], said
