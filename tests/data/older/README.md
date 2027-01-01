# Files an older molbuilder's own writer wrote

Each file here was written by the release or commit its name gives, run from
that release's own code (`git archive <commit> | tar -x`), never edited
after: `tests/test_reading_by_key.py` reads them to pin how today's readers
read a file that release wrote (`execution/job-contracts.md` § 6.1b, *A test
row builds the older file as that release wrote it*).

| file | written by | what it is |
|---|---|---|
| `template_2_26_4_run_settings.toml` | 2.26.4 (commit 8d7e2e620), `molbuilder describe` | the run-setting item tables of a SIESTA optimization's template, copied verbatim |
| `template_2_88_0_probe_push.toml` | 2.88.0, `molbuilder describe` | the PySCF probe's fixed-push item table, copied verbatim |
| `pairs/b4d31bf79-v3-slab.*` | b4d31bf79 (2026-06-28), the sidecar writer | a version-3 pair: a cell, `pbc` along x and y, no axis kinds |
| `pairs/5acbf6869-v4-slab.*` | 5acbf6869 (2026-07-04 09:34) | a version-4 slab: `pbc`, `"axis_kind": null`, `"vacuum": null` |
| `pairs/5acbf6869-v4-mol.*` | 5acbf6869 | a version-4 molecule: `"vacuum": null` |
| `pairs/2802deaec-v4-molvac.*` | 2802deaec (2026-07-04 09:58) | a version-4 molecule padded by 5 Å, the padding's meaning not stated |
| `pairs/6b5ef6f62-v6-nofrozen.*` | 6b5ef6f62 (2026-07-16) | a version-6 pair holding no atom: `"frozen_atoms": []` |
| `CO2_2_115_0.optical.nc` | 2.115.0 (commit 9084d9765), the carried CO₂ vibration's run, shipped unchanged to 2.119.0 (`git show 6be8d29c3:molbuilder/data/examples/vibration-frames-run/CO2/01_freq/run-0/CO2.optical.nc`) | the carried CO₂'s optical calls' data file, each frame's state stated (`/frames/state`, every call *finished*) |
| `calc_2_6_0/H2O-opt/` | 2.6.0 (commit 6dcf93967), `jobset init` | a SIESTA optimization of water as 2.6.0 described it: `task@1` with none of the job request's keys, its `template@2` recording the run settings (`diag_algorithm` `ScaLAPACK`, the default then), its `.source` pair |
