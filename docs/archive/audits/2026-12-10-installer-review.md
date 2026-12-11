# Review record — 2.105.0, the installer (plan § 1, learning back from femkit)

**Role:** record · **Domain:** ops · **Date:** 2026-12-10

What the release is: [`process/changelog.md`](?doc=process/changelog.md), its 2.105.0 row. The contract:
[`ops/installation.md`](?doc=ops/installation.md) § 2, § 4; [`ops/env-framework.md`](?doc=ops/env-framework.md)
§ 3.5, § 4.4, § 6.1, § 6.2, § 8; [`ops/deployment.md`](?doc=ops/deployment.md) § 0, § 1.0a;
[`execution/job-system.md`](?doc=execution/job-system.md) § 5.3.

The user's decisions in this release (2026-12-10): the `molbuilder` command in `~/.local/bin` ("install under
~/.local/bin, and make that clear user need to allow that path"); printed lines `molbuilder …`; "the host's rule
for every env" for channels; "keep a record" of what each env was built with; "doctor should detect this,
bootstrap should check and set this up" (which checkout runs); `atom_index` reading the run's index ("Read the
run's index"); `--skip-existing` dropped and `--no-skip-existing` renamed `--every-step`; the example runs made
again ("Re-make them"); `pyproject.toml`'s console script kept, PyPI to be designed ("I want to prepare this
project for PYPI").

## Round 1 — five readers (correctness and one-home on the installer and on the printer, notes-and-tests on the whole)

Lessons, in the user's words: *"Don't poke and test. Read the fucking code and understand the log."* — a failing
test is judged against the contract, never matched to the code's output. *"who runs a clone or a clone?"* — a case
nobody creates (a server started from inside a second clone) is dropped, never asked.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | A fast-suite test (`test_bootstrap_points_the_host_env_at_this_checkout[bootstrap]`) ran a real `conda install` through the real manager: a present env is now brought up, and its scratch env's audit found 19 packages missing (notes-tests) | fixed — the audit stood in (nothing missing), as the new tests do |
| 2 | `bootstrap`'s "from → to" read "before" after the path file was rewritten: the command (calling the host env) said "as before" when it moved, and with `--every-step` both lines did (correctness-A) | fixed — `checkout.checkouts` read before any install, handed to `_point_this_machine_here`; test rows plain and `--every-step` |
| 3 | `checkout.path_file_checkout` split the path file on whitespace: a checkout path with a space was cut (notes-tests, correctness-A) | fixed — the first line, as `site` reads it; the pointing test names `support.road.QUOTED_CHECKOUT` |
| 4 | The `--clean` refusal printed `molbuilder serve stop`, port 8000; the user's server is on 8888 (one-home-A, correctness-A) | fixed — the survey's lines passed through (each server by its port) and the stop said with its port; test rows exit 0 and 4 |
| 5 | `doctor` offered `bash <old checkout>/scripts/install-env.sh bootstrap` after a move; the same `bootstrap` line twice when the command was missing and the checkouts differed (correctness-A, one-home-A) | fixed — a checkout no longer there named so, with no line; each line said once; tests |
| 6 | `bootstrap` named `repair <env> --include-optional` where `doctor` names `repair <env>` (one-home-A) | fixed — `_fix_cmd("repair", name)`; untested (one line, doctor's own) |
| 7 | The probe measured `conda run` on the shell's active env (`CONDA_PREFIX`), base now that nothing is activated (one-home-B, below the line) | fixed — `sys.prefix`, its own; untested (a probe run) |
| 8 | `MOLBUILDER_CHANNELS="a, b"`: the shim kept the space (one-home-A) | fixed — trimmed as `channels_for` trims; untested |
| 9 | `molbuilder envs bootstrap --clean` said the install script had rebuilt the host env when nothing had (correctness-A) | fixed — the message says the install script rebuilds it from outside, naming its line |
| 10 | Homes: `~/.local/bin` built outside `config_dir`; the server record's format in two modules; the running-server filter, the host env's Python, the command's checkout and the PATH advice twice each (one-home-A) | fixed — `config_dir.user_bin_dir`; `serve_daemon.write_checkout`/`read_checkout`/`running_ports`; `checkout.host_python`, `command_checkout`, `path_advice`, `PATH_LINE` from the folder |
| 11 | Untrue words: README "activate once"; workflow "never assumes `molbuilder` on PATH"; three "environment active" (two chapters, the notebook); deployment's diagram, "five parts", two lines needing activation; installation M6 (two sentences) and "molbuilder's own always is" active (and `builds.py`); § 5.3 "never depends on PATH"; "every line" (changelog, installation § 4); § 2.1's order; "`--clean` removes every env"; the shim's header and "except one thing"; doctor.py's header and `__all__`; configuration.md's map; the `built:` and verdict wordings; `_cli` comments, short help, docstrings; `runwrap` escaper notes; test docstrings; the changelog's missing "run bootstrap once" (all readers) | fixed |
| 12 | `cli._spelled_in_full` maps `molbuilder` to `molbuilder` now (one-home-B, correctness-B); the fixture's leftovers for 2.104.0 (notes-tests) | fixed — removed (in the deletions list) |
| 13 | Changed behaviour untested: `--every-step`; the record kept by an install and not rewritten; the GPU offer while absent; doctor's one-checkout and server lines; the manager hand-down; `-I` against a decoy; refusal on exit 4; no *Proceed?* (notes-tests) | fixed — tests added |
| 14 | § 6.1 said "every repair"; the code wrote after a repair that installed; a plain bootstrap left a 2.104.0 env with no record forever (one-home-A, notes-tests, correctness-A) | fixed — bring-up keeps one where none is (`only_where_none`), never rewritten over hand changes; § 6.1 says so |
| 15 | The server's own processes run without `-I` in the folder `serve start` was typed in: a server started inside another clone loads it (correctness-B, correctness-A, notes-tests) | not a defect — the user: a case nobody creates; dropped |
| 16 | `test_script_doors` expected `fc, relax` (the code's order) (notes-tests) | not a defect in the expectation — the contract's listing order is `relax, fc` (`runs-of-points.md` § 2.4); the code was wrong: `atom_index` orders a run of points' points by its index (`runs.points_index_of`, `points_listed`), the CO₂ example re-made carrying its index (the user: "Read the run's index") |
| 17 | `--skip-existing` skips nothing now (one-home-A) | accepted — the user: dropped, `--no-skip-existing` renamed `--every-step`; changelog |
| 18 | `serve status --port N` advised `serve restart` etc. without `--port` (correctness-B, found not caused) | fixed — the port named |
| 19 | The project profile's M6 paragraph called `molbuilder <verb>` a finding (one-home-B, correctness-B, notes-tests) | fixed — the new § 5.3 rule |
| 20 | A `.condarc` listing only `defaults` drops conda-forge for every env (one-home-A) | left as is — the host env already failed there; no working road breaks |
| 21 | `install.channels_for` shares a name with `monitor.channels_for`; `Checkouts.this_command` beside `command` (one-home-A) | `this_process` fixed; `channels_for` left as is — each read module-qualified |
| 22 | Two documents restating one rule (deployment § 0 / env-framework § 6.2; § 5.3 / installation § 4) (one-home-A, one-home-B) | fixed — pointers |
| 23 | env-framework: § 3.5 named no function; short version lacked § 3.5/6.1/6.2; § 8 lacked the refusal; § 6.2 lacked the server line; a cross reference (one-home-A) | fixed |
| 24 | The shim spells `molbuilder serve status` / `stop` as shell literals beside the printer (one-home-B) | left as is — the shell cannot import the printer |
| 25 | `path_file_checkout` globs `lib/python3*/site-packages` where the writer asks `purelib` (one-home-B) | left as is — one location on Linux conda envs |
| 26 | `serve foreground` on a held port rewrites that port's record before failing to bind; `config_dir.__all__` lacking names (correctness-B, dropped by its own triage) | `serve_checkout_file` added to `__all__`; the rest not a defect |
| 27 | The compatibility notes for supervisors older molbuilders started (`_PREDATES_NOTE`, "kept no host") (correctness-B, found not caused) | later — plan |
| 28 | The example runs' decks carry 2.104.0's spelling | accepted — the user: "Re-make them"; re-made, CO₂ identical, methanol within 1.3·10⁻⁶ cm⁻¹ |

## Round 2 — four new readers (correctness on the installer; correctness on the printer, the server's record, the point order and the examples; one home with the documents read whole; notes and tests)

Lesson: a test that names a behaviour must stand in the machine and look where the behaviour shows —
the GPU offer's test read this machine's envs and passed on another block's line.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | The GPU-offer test read the real machine (GPU SIESTA installed here) and passed on the opt-in block's line; the no-*Proceed?* test passes on 2.104.0 (a guard); the `--every-step` test pinned the flag's name only (notes-tests-2) | fixed — the machine stood in, the assertion inside NEXT STEPS; *Proceed?* asked when an env that is there lacks a package, a new test; an opt-in env under `--every-step` only brought up, a new test |
| 2 | Untested: a failed bring-up failing `bootstrap`; an install keeping the record; bootstrap never rewriting a record over hand changes; the shim's trim; a foreign file at the command's place; nothing guarding a printed `-m molbuilder` line (notes-tests-2) | fixed — a test each; `support.road.printed_commands` fails a line printed through a Python |
| 3 | The listing order applied only when the run of points' own folder was named; one folder up, `fc, relax` (correctness-B2, one-home-2) | fixed — `atom_index._runs_under` orders the folders below each run of points it meets by that run's index, a folder holding points (`optical/`) at its first point's place |
| 4 | The command file and the build record written outside the one writer (configuration.md § 2.3) (one-home-2) | fixed — `persist.write_bytes` (the command at 0755) |
| 5 | `doctor` composed `bootstrap` lines outside `hints.fix_cmd` and spelled the install script's place twice (one-home-2) | fixed — `hints.install_script_of`, `fix_cmd(..., checkout=)` |
| 6 | The record's words ("last install or repair left it") untrue after a `bootstrap` that only kept it (notes-tests-2, one-home-2) | fixed — "since molbuilder kept its record (date)", in the record, `doctor`, the docstrings and the changelog |
| 7 | `--clean`'s plan said "present, every step runs again" for envs it removes (correctness-A2) | fixed — "present, removed and built again (--clean)", `2. rebuild` |
| 8 | Untrue words: vibration.md § 6.9 (the carried index "left out"); vibration-postprocessing's listing; four citations of runs-of-points § 2.4 (§ 1.1, § 2.3); § 5.3 and installation § 4 "a *next:* line of doctor" is an env command; § 5.3's help examples "through the printer"; "once that folder is on PATH"; "Beside each env, two rows"; installation § 2's "as before"; a `_cli` banner; deployment's release step (restart before bootstrap); the changelog without the refusal's order; test notes (all readers) | fixed |
| 9 | `runs.points_index_of` and `points_listed` missing from architecture.md § 2.1's list and runs-of-points § 5's "who asks" (one-home-2) | fixed |
| 10 | `catalogue.template.toml` names `molbuilder envs doctor molbuilder-pySCF` — doctor takes no env, and the line now runs (one-home-2, found not caused) | fixed — doctor's report named in words |
| 11 | The install script offered `<python> -m pip install …` for the host's optional extras; its header named a package list it no longer holds (correctness-A2, found not caused) | fixed — `repair molbuilder --include-optional` by the launcher; the header names `host-env.txt` |
| 12 | `pyproject.toml`'s `molbuilder` console script (one-home-2) | left as is — the user: prepare for PyPI; the entry is what a pip install puts on PATH; PyPI distribution goes in the plan |
| 13 | The host env's fallback channel in two homes, the shim's `-c conda-forge` and `_HOST.channels` (one-home-2, found not caused) | later — plan (a `channel` line in `host-env.txt`) |
| 14 | The `--clean` refusal names `molbuilder serve stop` before a first 2.105.0 bootstrap wrote the command (notes-tests-2) | not a defect — the changelog says to run `bootstrap` once first |
| 15 | `write_built_with` raises on a read-only `conda-meta` (correctness-A2, dropped by its triage) | not a defect — a shared read-only env is no road here |
| 16 | `points_index_of` builds `RunNames(label, stage)` as `Run.names` does (one-home-2) | not a defect — `RunNames` is the one composer; each asks it |

## The last read — one new reader of round 2's fixes

| # | finding | verdict |
|---|---|---|
| 1 | The re-made CO₂ decks still carried the catalogue's old help line (`see molbuilder envs doctor molbuilder-pySCF`): the examples were made before the catalogue was corrected, and a hand edit would break the index's deck hashes | fixed — the example runs made again as the last code step |
| 2 | The point order fell back to name order for a folder below a run of points (`optical/`, a transport frame's folder) | fixed — the walk starts from the enclosing run's index; the stage above a run of points tested (`test_script_doors`); below a run's root untested (no shipped run holds such a folder) |
| 3 | The carried index also changes `list_runs` and the Results point card on the carried CO₂; the changelog named the refusal alone | fixed — the changelog row says all three |
| 4 | deployment § 0's release step promised "what its recipe gained"; `bootstrap` gives what the audit finds missing | fixed — and names `--every-step` and `install <name>` for a changed recipe step |
| 5 | `--clean`'s plan called the host env "every step runs again"; the install script rebuilds it | fixed — "rebuilt by the install script before it hands over (--clean)" |
| 6 | A comment with the record's old wording; `runs.__all__` without the two new doors; `hints`' comment block above the wrong function | fixed |

## The final read — one new reader of the last read's fixes

| # | finding | verdict |
|---|---|---|
| 1 | The last read's fix #2 placed each folder below a run with `relative_to` its resolved root: a folder typed relative below a run of points (`atom-index P/spectrum/CO2/01_freq/run-0/optical`) raised a bare `ValueError` where 2.104.0 refused it by name | fixed — each folder's place from `calcdirs.where(d).point`; `test_a_folder_below_a_run_of_points_names_its_points_in_the_runs_order`, relative and absolute, the calls out of name order |
| 2 | The changelog row gave the refusal's new order as the carried CO₂'s alone | fixed — its own clause, every run of points |
| 3 | `--clean`'s help said "WIPE each env" | fixed — the default stack (and GPU SIESTA with `--include-source-builds`); an opt-in env that is there only brought up |

## The final reader of the crash fix

No findings: the order of the run folders a refusal names is the only answer that changed, at every level and
for every path form tried (relative, absolute, `.`, `..`, through a symlink); the crash it fixes was never
released.

## Tally

53 findings in four reads (five readers, four new readers, the reader of round 2's fixes, the reader of the last
read's fixes) and a final reader with none: **40 fixed** (one, #26, partly — `serve_checkout_file` into
`config_dir.__all__`, the rest not a defect), **2 accepted** (the flag's rename, the example runs made again),
**2 later** (the compatibility notes for supervisors older molbuilders started; the host env's fallback channel in
two homes), **4 left as is**, **5 not a defect**.

## Each topic and the test that pins it

| topic | test | on 2.104.0 |
|---|---|---|
| printed lines `molbuilder …` | `test_cli.py::test_help_names_the_program_as_a_person_types_it`; `test_printed_commands_run.py::test_a_printed_line_runs_in_any_shell_through_the_molbuilder_command` (with a decoy `molbuilder/` in the folder: `-I`); `support/road.printed_commands` fails a line printed through a Python | fail at the Usage line; at the printed line |
| the command written, from → to, PATH, the manager handed down | `test_envs_install.py::test_bootstrap_points_this_machine_at_this_checkout_and_says_from_what` (plain and `--every-step`, a quoted checkout); `::test_the_molbuilder_command_hands_down_the_manager_found` | fail at the command's text; the hand-down a new door's |
| doctor's machine block | `::test_doctor_names_each_checkout_when_they_differ_and_the_command`; `::test_doctor_says_one_checkout_once_and_moves_a_server_by_its_port`; `::test_a_file_at_the_commands_place_that_is_not_molbuilders` | fail at doctor's output |
| the server's checkout record | `test_serve_verbs.py::test_the_server_records_the_checkout_it_loaded_and_status_says_it` | fails at the record |
| bring-up of envs that are there | `::test_a_plain_bootstrap_gives_an_env_that_is_there_what_its_audit_finds_missing`; `::test_bootstrap_fails_where_an_env_is_not_brought_up`; `::test_bootstrap_every_step_installs_each_default_env_and_brings_up_the_rest`; `::test_bootstrap_every_step_only_brings_up_an_opt_in_env` | fail at the dispatched installs, the exit, the calls |
| questions first; *Proceed?* | `::test_bootstrap_asks_its_questions_before_it_installs`; `::test_bootstrap_asks_proceed_before_bringing_an_env_up`; `::test_bootstrap_asks_no_proceed_when_nothing_is_to_install` | fail at the order; at *Proceed?*; the last a guard |
| channels | `::test_every_env_takes_its_channels_by_the_hosts_rule` (the no-`.condarc` row a guard); `::test_the_shim_trims_the_channels_it_is_given` | fail at the argv; at the create line |
| the build record | `::test_doctor_says_what_changed_in_an_env_since_molbuilder_built_it`; `::test_an_install_keeps_what_it_left_in_the_env`; `::test_bootstrap_never_rewrites_a_record_over_what_changed_since`; `::test_an_install_keeps_what_it_left_and_a_second_keeps_its_date` | fail at doctor's words; at the record; the last two a new door's |
| `--clean` refused under a server | `::test_shim_clean_is_refused_while_a_server_runs_from_the_host_env` (exit 0 and 4) | fails at the removal |
| true next steps | `::test_bootstrap_offers_gpu_siesta_only_while_it_is_absent`; `::test_bootstrap_offers_gpu_siesta_while_it_is_absent` | fails; a guard |
| the point order | `spectra/test_script_doors.py::test_the_atom_index_map_of_a_carried_run_says_why_it_has_none` (the run, the stage); `::test_a_folder_below_a_run_of_points_names_its_points_in_the_runs_order` (relative and absolute) | fail at the names' order |
| the scratch host env not installed into by a test | `::test_bootstrap_points_the_host_env_at_this_checkout` (the audit stood in) | — |

Untested, named: bootstrap's repair line (`fix_cmd("repair", name)`), the probe measuring its own env
(`sys.prefix`), the `molbuilder envs bootstrap --clean` note naming the install script, the serve verbs' port in
their advice, `--clean`'s plan words, and the order below a run of points on a real transport run (no shipped run
holds one; a copy of the carried CO₂ with an `optical/` container stands in).

The whole non-e2e suite: 7803 passed. No e2e run: nothing in this release shows only in the engine or the
browser — the example runs, made again through the jobset road, ran both engines and both notebooks.
