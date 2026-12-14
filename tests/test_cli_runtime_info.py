"""The ``molbuilder runtime-info`` CLI: the file it reads, and the name it
writes beside it.  See cli.py::cmd_runtime_info.
"""
from __future__ import annotations

import numpy as np
from click.testing import CliRunner

from molbuilder.cli import cli
from molbuilder.pyscf.input import CREATED_BY
from molbuilder.trajectory_log.emitter import MolwatchEmitter


def test_unknown_format_exits_nonzero(tmp_path):
    """A file no parser reads is refused, and nothing is written.  THE SILENT
    FAILURE: exit 0 with an empty sidecar.  ``--out`` names the file, so the
    refusal reached is the parser's and not the one of a name no role reads
    back."""
    p = tmp_path / "garbage.txt"
    p.write_text("not a SIESTA or PySCF output\n")
    out = tmp_path / "info.json"
    result = CliRunner().invoke(cli, ["runtime-info", str(p), "--out", str(out)])
    assert result.exit_code == 2, result.output
    assert not out.exists()


class _Mol:
    """What the progress log's writer asks of a molecule: two atoms."""
    natm = 2

    def atom_coords(self, unit="Ang"):
        return np.zeros((2, 3))

    def atom_symbol(self, i):
        return "O"


def test_the_runtime_info_is_named_beside_the_file_on_its_stem(tmp_path):
    """`project-layout.md` § 5.3, ``<base>.runtime_info.json`` -- one per
    run: named on the stem the file's own role leaves.  The progress log is
    the run's own writer's (`trajectory_log.emitter`), named as a stage's
    run names it.  THE SILENT FAILURE: a name cut at the last dot --
    ``job_01_relax.molwatch.runtime_info.json`` beside the progress log --
    which no reader of the run reads back."""
    read = "job_01_relax.molwatch.log"
    MolwatchEmitter(str(tmp_path / read), "job", _Mol(), engine="pyscf",
                    generator=CREATED_BY,
                    runtime_info={"mpi_np": 2})
    result = CliRunner().invoke(cli, ["runtime-info", str(tmp_path / read)])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != read) == [
        "job_01_relax.runtime_info.json"]


def test_the_map_runtime_info_writes_is_read_back_from_its_file(tmp_path):
    """`model/overview.md` § 2.2b, F1: the file `runtime-info` writes states
    its atoms' map inside itself, and a person's script reads it back from
    that file (`postprocess.atom_index_map`) -- where it was written, as a
    copy outside any run, and under a name of the person's (`--out`).  THE SILENT FAILURE: the map the file holds not
    read, the copy refused as stating none."""
    from molbuilder.postprocess import atom_index_map
    read = "job_01_relax.molwatch.log"
    MolwatchEmitter(str(tmp_path / read), "job", _Mol(), engine="pyscf",
                    generator=CREATED_BY, runtime_info={"mpi_np": 2})
    result = CliRunner().invoke(cli, ["runtime-info", str(tmp_path / read)])
    assert result.exit_code == 0, result.output
    written = tmp_path / "job_01_relax.runtime_info.json"
    copy = tmp_path / "elsewhere" / written.name
    copy.parent.mkdir()
    copy.write_bytes(written.read_bytes())
    # ...and under a name the person gave it (`--out`).
    named = tmp_path / "elsewhere" / "info.json"
    result = CliRunner().invoke(cli, ["runtime-info", str(tmp_path / read),
                                      "--out", str(named)])
    assert result.exit_code == 0, result.output
    for f in (written, copy, named):
        atoms = atom_index_map(f)
        assert atoms.stated_by == str(f), atoms.stated_by
        assert list(atoms.engine) == [0, 1]
