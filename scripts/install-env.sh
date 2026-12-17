#!/usr/bin/env bash
#
# scripts/install-env.sh -- thin bootstrap shim for `molbuilder envs`.
#
# DESIGN INVARIANT (read this before editing):
#
#   This script does ONE thing -- solve the chicken-and-egg of
#   "you can't run `molbuilder envs ...` until the molbuilder host
#   env exists."  Everything else lives in the Python CLI
#   (``molbuilder envs <subcommand>``).
#
#   The script's role:
#     1. Locate conda / mamba (PATH, MAMBA_EXE/CONDA_EXE, CONDA_PREFIX
#        walk, common install prefixes on disk).  Report what it
#        found and ask the user to confirm (unless --yes is passed).
#     2. On ``bootstrap``: ensure the host env exists (auto-create
#        from molbuilder/envs/host-env.txt if missing).
#     3. Forward "$@" verbatim to `-m molbuilder envs ...` on the host
#        env's own Python, by its path (docs/ops/installation.md M6) --
#        ``examples`` alone to `-m molbuilder examples`: molbuilder's
#        example notebooks written into the projects tree, a top-level
#        command, which installation runs too (installation.md § 2.1; the
#        user, 2026-11-27: "shall we have a verb/script option just to
#        reinstall/refresh the example in the project folder?").
#
#   TWO flags break rule 3, and only two: ``--gcc <X.Y>`` and
#   ``--python <X.Y>``.  Both are consumed here and re-exported
#   (MOLBUILDER_GCC / MOLBUILDER_PYTHON) instead of being forwarded,
#   because recipes.py reads those variables at IMPORT time into
#   module-level recipe data -- a Python-side option would arrive
#   after the value it must change was already frozen.
#   Any future shim-consumed flag needs a forcing reason of that kind;
#   without one it belongs in Python with everything else.
#
#   AND THEY ARE PARSED BEFORE ANYTHING READS THEM.  `--python` also
#   reaches a bash array here (the host env's package list), which
#   `--gcc` never did, so the parse must happen before that array is
#   built.  It is -- see "THE SHIM'S OWN FLAGS ARE PARSED FIRST".
#
#   Everything else -- recipe-name validation, --rebuild component
#   lookup, --check / --dry-run semantics,
#   per-component preflight, doctor reports -- lives in Python where
#   the Recipe / BuildSpec data lives.  See docs/design.md
#   (2026-06-24 decision-log: thin-shim rewrite) for the architectural
#   rationale and the drift-bug history that motivated it.
#
# BASE-SYSTEM ASSUMPTION:
#
#   The system provides ``conda``, ``mamba`` OR ``micromamba`` -- the
#   same three the Python probe accepts, in the same order.  micromamba
#   is often the only manager available on HPC clusters where the user
#   cannot install Miniconda, and this script used to probe only the
#   first two by name: on such a host it exited 2 with "no env manager
#   found" while ``python -m molbuilder envs doctor`` found one fine.
#   No other tools required.  The script does not install conda for you -- that
#   is the OS / cluster admin's job (Miniforge / Miniconda).
#
#   Detection is robust: PATH first, then activation-hook env vars
#   (MAMBA_EXE / CONDA_EXE), then a walk up CONDA_PREFIX (when an
#   env is active), then a search of common install prefixes on
#   disk (handles the very common case where ``conda`` is a shell
#   function loaded in interactive shells but the binary in
#   ``~/miniconda3/bin/`` isn't on PATH for sub-shells / scripts).
#   If all four fail, the script tells the user where it looked
#   and exits 2 -- it does NOT silently install anything.
#
# COMMAND SHAPE (1:1 with `molbuilder envs <subcommand>`; `examples` with
# `molbuilder examples`):
#
#     # First-time install on a fresh machine:
#     bash scripts/install-env.sh bootstrap --yes
#     bash scripts/install-env.sh bootstrap --include-source-builds --yes
#
#     # Post-bootstrap operations (same as `molbuilder envs ...`):
#     bash scripts/install-env.sh list
#     bash scripts/install-env.sh doctor
#     bash scripts/install-env.sh install molbuilder-siesta-gpu --yes
#     bash scripts/install-env.sh install molbuilder-siesta-gpu --rebuild=siesta --yes
#     bash scripts/install-env.sh install molbuilder-siesta-gpu --clean --yes
#     bash scripts/install-env.sh install molbuilder-siesta --check
#     bash scripts/install-env.sh install molbuilder-siesta --dry-run
#
#   This shim is the canonical entry point.  molbuilder is not
#   pip-installed into the host env: before ``bootstrap`` has run there is
#   no ``molbuilder`` command; bootstrap writes it, ~/.local/bin/molbuilder
#   (docs/ops/installation.md section 4), and the path file it finds the
#   package through (docs/ops/deployment.md section 0).  The shim works
#   before that, from any CWD.
#
# EXIT CODES:
#   0 = OK
#   1 = a step failed -- inside the Python layer, or the shim's own host-env
#       python resolution
#   2 = usage error / no conda manager / user declined the manager prompt /
#       host env missing for non-bootstrap / --dry-run before the host env

set -euo pipefail

# ---- repo root resolution ------------------------------------------------
#
# molbuilder is NOT pip-installed (intentional convention -- the
# host env's site-packages does not contain ``molbuilder``).  So the
# shim's ``-m molbuilder`` puts the repo on PYTHONPATH: before
# ``bootstrap`` has written the host env's path file it is the only way
# the package is found, and after, it keeps the shim on THIS checkout.
# Resolving
# the repo root from the script's own location lets us call the
# shim from any CWD; the user's CWD is preserved.  (A ./molbuilder.json
# is NOT read -- retired 2026-08-31; the machine config has one home.)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# A WORD AS PYTHON'S shlex.quote WRITES IT: bare when every character is one
# a shell reads as itself, else single-quoted, each ' written '"'"'.
_sh_quote() {
    local s=$1 q="'\"'\"'"
    if [[ -n "$s" && "$s" =~ ^[A-Za-z0-9_@%+=:,./-]+$ ]]; then
        printf '%s' "$s"
    else
        printf "'%s'" "${s//\'/$q}"
    fi
}
# THIS SCRIPT AS TYPED, by the checkout's full path, so a line it prints runs
# typed in any folder -- the spelling molbuilder prints too, quoted by the
# same rule (`envs.hints.LAUNCHER`; docs/ops/installation.md § 2).
LAUNCHER_TYPED="bash $(_sh_quote "${SCRIPT_DIR}/install-env.sh")"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

# The host env is always `molbuilder` -- one name, no override
# (docs/configuration.md § 2.1c; user, 2026-10-02).
HOST_ENV="molbuilder"
MB_WANT_HELP=0

# AUTO_YES is set by the main case below when any arg is ``--yes``
# / ``-y``.  The env-manager confirmation prompt and any other
# interactive prompt the script owns skip when this is set.  CI /
# HPC batch always passes --yes anyway.
AUTO_YES=0
# Set by the arg scan below.  The shim has to know about --dry-run for
# ONE reason: the flag promises not to install, and the host-env create
# this script owns happens BEFORE the Python layer that honours it.
MB_DRY_RUN=0
# Set by the arg scan below.  The shim has to know about --clean for the same
# reason it owns the host env's CREATE: this process dispatches the HOST env's
# python, so the Python layer cannot wipe the env it is running from.  Bash
# here is running ${ENV_MGR} from outside that env, where `env remove` is an
# ordinary command.
MB_CLEAN=0
# THIS INVOCATION CHANGES NOTHING.  `--dry-run`, `--check` and `--help` each
# ask a question and install nothing, and every one of them therefore implies
# --yes (there is no confirmation to give) AND forbids the `--clean` wipe.
#
# ONE FLAG FOR ONE CONCEPT, and that is the fix rather than tidying.  Written
# as three separate `AUTO_YES=1` arms on 2026-09-18, it silenced the
# confirmation without guarding the wipe -- so `bootstrap --clean --help`
# REMOVED AND REBUILT the host env before printing help, unprompted, and
# `bootstrap --clean --check` did the same before dying on a flag `bootstrap`
# does not even define.  The file already records this exact bug being fixed
# once for the create path ("asking for help performed a multi-GB conda
# create, with the prompt deliberately silenced, before any help text
# appeared"); three parallel booleans is how it came back.
MB_NO_ACTION=0
ORIGINAL_ARGS=("$@")

# ---- THE SHIM'S OWN FLAGS ARE PARSED FIRST -------------------------------
#
# Moved here from the bottom of the file on 2026-09-14, and the move is the
# fix for a real bug rather than tidying.  `HOST_CONDA_PACKAGES` below is
# built at TOP LEVEL, so its `python=${MOLBUILDER_PYTHON:-...}` entry
# expands the moment control reaches it.  With this block still ~400
# lines further down, `bootstrap --python 3.13` built the HOST env on 3.12
# and every other env on 3.13 -- a split, silently, because only the
# exported-variable form was in the environment early enough.
#
# `--gcc` never had the problem: MOLBUILDER_GCC is read Python-side only, so
# its export order never mattered.  `python=` is the first of these values
# to cross into a bash array, and it crossed at the wrong point in the file.
#
# The rule this encodes: consume your own flags before defining anything
# that reads them.
# ---- --gcc <X.Y>: pin the source-build toolchain ------------------------
#
# Intercepted HERE, in the shell, and EXPORTED rather than forwarded to
# the Python layer.  recipes.py reads MOLBUILDER_GCC at IMPORT time into
# the module-level ``_GCC_VERSION``; a Python-side flag would arrive
# after the value it needs to change was already frozen.
#
# Stripped from "$@" before the subcommand dispatch below, so
# ``--gcc 14.3 install siesta-gpu`` and ``install siesta-gpu --gcc=14.3``
# both work -- the dispatch must see the SUBCOMMAND as $1.
# ORIGINAL_ARGS was captured at the top of the file and still holds the
# flag, so the re-exec hint the conda probe prints stays runnable.
#
# Runs BEFORE the no-subcommand check so a bare ``--gcc 14.3`` (no
# subcommand) still lands on the usage message rather than an unbound
# $1 under ``set -u``.
# Shape-check the value rather than passing it straight through: a typo
# like ``--gcc 14,3`` or ``--gcc gcc14`` would otherwise reach the conda
# solver as ``gcc_linux-64=14,3`` and fail minutes later, after the host
# env work, with a message about a package spec rather than about the
# flag the user mistyped.  Deliberately narrow: the flag is the guided
# path, MOLBUILDER_GCC is the expert one and skips this check.
#
# Note what the env var can and CANNOT do.  recipes.py renders
# ``gcc_linux-64={_GCC_VERSION}`` -- it always supplies the ``=`` -- so
# a wildcard (``14.*``) works but a range (``>=13,<15``) becomes the
# malformed ``gcc_linux-64==>=13,<15``.  The message below says only
# what is true; do not widen it to "any conda spec".
_mb_set_gcc() {
    if ! [[ "$1" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
        echo "[molbuilder] --gcc wants a version like 14.3 (got '$1')." >&2
        echo "[molbuilder] Need a wildcard? export MOLBUILDER_GCC='14.*' instead." >&2
        exit 2
    fi
    export MOLBUILDER_GCC="$1"
}

# --python <X.Y>: the interpreter every env is built on.
#
# Consumed here for the same forcing reason as --gcc: recipes.py reads
# MOLBUILDER_PYTHON at IMPORT time into module-level recipe data, so a
# Python-side option would arrive after the value it must change was frozen.
#
# THE FLOOR IS CHECKED HERE BECAUSE HERE IS WHERE IT IS CHEAP.  It is
# pyproject.toml's `requires-python`, read from that file (_MB_PYTHON_FLOOR):
# an env below it builds for minutes and then cannot `import molbuilder` --
# from inside the very env this script then dispatches into.  A shape check
# costs nothing and fails in the first second.
# The upper end is not guessed at: whether conda-forge has rdkit/openbabel/
# sisl for a given python is the solver's question, and it answers it.
#: the floor's minor version, as pyproject.toml's `requires-python = ">=3.N"`
#: states it -- the one statement of it.
_MB_PYTHON_FLOOR="$(sed -n 's/^requires-python = ">=3\.\([0-9][0-9]*\)"$/\1/p' "$REPO_ROOT/pyproject.toml")"
if [ -z "$_MB_PYTHON_FLOOR" ]; then
    echo "[molbuilder] pyproject.toml states no requires-python = \">=3.N\" -- the floor --python is checked against." >&2
    exit 2
fi
_mb_set_python() {
    # NO LEADING ZEROS.  `[0-9]+` admitted `3.09`, and bash then read `09` as
    # an invalid octal literal in the `(( ))` below: the test errored to
    # stderr, the `if` was simply not taken (and `set -e` does not fire inside
    # an `if` condition), so a version BELOW the floor sailed through to the
    # solver.  Measured 2026-09-14.
    if ! [[ "$1" =~ ^3\.(0|[1-9][0-9]*)$ ]]; then
        echo "[molbuilder] --python wants a minor version like 3.12 (got '$1')." >&2
        echo "[molbuilder] A bare major ('3') is not a pin -- conda reads it as 3.*." >&2
        exit 2
    fi
    local _minor="${1#3.}"
    if (( _minor < _MB_PYTHON_FLOOR )); then
        echo "[molbuilder] --python $1 is below molbuilder's floor." >&2
        echo "[molbuilder] pyproject.toml declares requires-python >= 3.$_MB_PYTHON_FLOOR:" >&2
        echo "[molbuilder] molbuilder's code uses that Python's syntax -- the" >&2
        echo "[molbuilder] env would build and then fail at 'import molbuilder'." >&2
        exit 2
    fi
    export MOLBUILDER_PYTHON="$1"
}

_MB_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gcc)
            if [[ -z "${2:-}" || "${2}" == -* ]]; then
                echo "[molbuilder] --gcc needs a version, e.g. --gcc 14.3" >&2
                exit 2
            fi
            _mb_set_gcc "$2"
            shift 2
            ;;
        --gcc=*)
            _mb_set_gcc "${1#--gcc=}"
            shift
            ;;
        --python)
            if [[ -z "${2:-}" || "${2}" == -* ]]; then
                echo "[molbuilder] --python needs a version, e.g. --python 3.12" >&2
                exit 2
            fi
            _mb_set_python "$2"
            shift 2
            ;;
        --python=*)
            _mb_set_python "${1#--python=}"
            shift
            ;;
        *)
            _MB_ARGS+=("$1")
            shift
            ;;
    esac
done
# ``${a[@]+"${a[@]}"}`` -- the empty-array guard.  A bare
# "${_MB_ARGS[@]}" on an empty array is an unbound-variable error under
# ``set -u`` on bash < 4.4, which is still what some HPC login nodes ship.
set -- ${_MB_ARGS[@]+"${_MB_ARGS[@]}"}
# Announce only an OVERRIDE.  The recipe's own default is already a pin
# (14.3), so silence here means "the vetted default"; a line here means
# the user or their environment moved off it, which is worth seeing --
# including when MOLBUILDER_GCC came from the environment rather than
# the flag, since that is the case nobody remembers setting.
# The VALUE is not compared against a hardcoded default here: the recipe
# derives it per SIESTA tag (`_GCC_PIN_BY_SIESTA_REF`), so a literal in bash
# would go stale the day that table gains a row -- and the old line printed
# "toolchain override: ...=14.3 (recipe default is 14.3)" for the very
# invocation this file documents.  Say only what bash can know: a value was
# supplied from outside.  Python prints what it resolved.
if [[ -n "${MOLBUILDER_GCC:-}" ]]; then
    echo "[molbuilder] toolchain pinned from the environment:" \
         "gcc/gxx/gfortran_linux-64=${MOLBUILDER_GCC}" >&2
fi
if [[ -n "${MOLBUILDER_PYTHON:-}" ]]; then
    echo "[molbuilder] python pinned from the environment:" \
         "python=${MOLBUILDER_PYTHON} (every env, no exception)" >&2
fi


# ---- usage ---------------------------------------------------------------

usage() {
    # ITS EXAMPLES AS TYPED: written below against the checkout's root,
    # printed by the full path (LAUNCHER_TYPED) -- the text kept a quoted
    # heredoc, so its backquotes are never run.
    local text typed
    text="$(_usage_as_written)"
    # Assigned, not expanded inside double quotes: bash 4.2 keeps a quoted
    # replacement's quotes there (its compat42), and 5.2 reads an unquoted
    # one's `&`.
    typed=${text//"bash scripts/install-env.sh"/"${LAUNCHER_TYPED}"}
    printf '%s\n' "${typed}"
}

_usage_as_written() {
    cat <<'EOF'
molbuilder env installer -- thin shim over `molbuilder envs ...`.
Base-system requirement: conda OR mamba installed on the system
(the script probes PATH, MAMBA_EXE / CONDA_EXE, CONDA_PREFIX, and
common install prefixes -- you don't need to set anything if it's
in a standard location).  Asks you to confirm the detected env
manager unless you pass --yes / -y.

==============================================================
COMMON TASKS (copy-paste any of these):

# 1. First-time setup -- creates host env + every conda backend:
bash scripts/install-env.sh bootstrap --yes

# 2. Install GPU SIESTA (source-built; tens of minutes, and it
#    needs room -- preflight prints your free space first).
#    HOST ENV MUST ALREADY EXIST (run #1 first if it doesn't):
bash scripts/install-env.sh install molbuilder-siesta-gpu --yes

# 3. Do #1 + #2 in one shot:
bash scripts/install-env.sh bootstrap --yes --include-source-builds

# 3b. REBUILD every env from scratch (the exact-rebuild door).
#     An ordinary `bootstrap --yes` gives every env already present --
#     an opt-in one included -- what doctor's audit finds missing, then
#     runs the post-install steps of one whose check fails
#     (env-framework.md § 4.4);
#     `bootstrap --every-step --yes` runs every install step again
#     on each default env.  Use --clean when
#     you want the solve a fresh machine would get.  Refused while a
#     molbuilder server runs from the host env.  Everything in
#     those envs that is not in a recipe is destroyed -- including
#     hand-installed pip extras like playwright (see TEST TOOLING):
bash scripts/install-env.sh bootstrap --clean --yes

# 4. Rebuild a GPU SIESTA component after iterating on a patch:
bash scripts/install-env.sh install molbuilder-siesta-gpu --rebuild=siesta --yes
bash scripts/install-env.sh install molbuilder-siesta-gpu --rebuild=elpa --yes
bash scripts/install-env.sh install molbuilder-siesta-gpu --rebuild=all --yes

# 5. Repair missing packages flagged by doctor's audit:
bash scripts/install-env.sh repair molbuilder-pySCF
bash scripts/install-env.sh repair <recipe> --include-optional

# 6. Free disk space: delete build-only dirs (cmake build trees, ccache,
#    src/, pip cache) from a source-build env; keep installed binaries.
#    Typically reclaims 3-5 GB on molbuilder-siesta-gpu.
bash scripts/install-env.sh clean molbuilder-siesta-gpu --dry-run
bash scripts/install-env.sh clean molbuilder-siesta-gpu --yes

# 7. Health check / verify everything:
bash scripts/install-env.sh doctor

# 8. Re-seed / inspect the per-user config directory (bootstrap
#    already ran this; it keeps a file you wrote -- a value you type
#    replaces its one key -- so re-running is safe):
bash scripts/install-env.sh init-config

#    ... or only write molbuilder's example notebooks into the projects
#    tree's notebooks/examples/ again (init-config writes them too):
bash scripts/install-env.sh examples

# 9. TEST TOOLING (optional -- only if you run the test suite):
bash scripts/install-env.sh install molbuilder --with-dev-tools --yes
#
#    Installs node, the JS test packages (jsdom, from the lockfile
#    molbuilder/envs/js/), playwright, pytest-playwright and a headless
#    chromium INTO the host env.  Left out of a default install
#    because none of it is needed to RUN molbuilder and the browser
#    is a ~115 MB download.
#
#    IT ALL STAYS INSIDE THE ENV.  The browser goes to
#    $CONDA_PREFIX/share/ms-playwright, not ~/.cache/ms-playwright
#    (measured 1.3 GB there, outside every env and surviving
#    `conda env remove`), via an activate.d hook that also sets the
#    variable for the pytest process; the JS packages go to
#    $CONDA_PREFIX/share/molbuilder-js, npm's cache inside the env
#    too.  Nothing needs root:
#    `playwright install-deps` is NOT run and must not be -- it
#    installs distro packages as root.  A host missing those shared
#    libraries is a host prerequisite, like conda itself.
#
#    This was four hand-typed commands until 2026-09-18, one of which
#    (`pip install ".[e2e]"`) installed the PROJECT to reach its
#    extras and so had to be followed by `pip uninstall -y molbuilder`
#    to stop a stale wheel shadowing your working tree.  Declaring the
#    packages in the recipe removes that step entirely.
#
#    Check what you have:
bash scripts/install-env.sh doctor      # the `opt-in:` row for molbuilder
==============================================================

Post-bootstrap subcommands (forwarded verbatim to the Python CLI):

  THE FLAG REFERENCE IS PYTHON'S, NOT THIS FILE'S.  For any subcommand:

      bash scripts/install-env.sh <subcommand> --help

  (That needs the host env, because the help text comes from the Python
  CLI that lives in it -- so after `bootstrap` it always works.)

  That is deliberate.  This text used to re-specify every flag, and it
  drifted in four places at once -- it was missing `repair` entirely, and
  missing --force-resume and --include-version-fix, both of which the
  Python layer PRINTS as the command to run when it wants you to fix
  something.  A second copy of a flag surface that nothing can keep in
  sync is worse than no copy.

  list            show every recipe + whether the env exists
  doctor          health report: which envs exist, verify, need help
  init-config     seed the per-user config directory: molbuilder.json as a
                  TEMPLATE (every section present and empty, each commented
                  with who fills it), secrets/ + its README, environments/,
                  and this machine's environment.json.  ASKS two things --
                  how this machine enters a conda env (written to
                  molbuilder.json as `env_init`, which `jobset probe` copies
                  into the record) and where the project tree lives --
                  because install time is the one moment the answer is
                  known; each only where molbuilder.json does not say.
                  --activation states the first, --projects PATH the
                  second, replacing what the file says; --yes takes both
                  defaults and prints them.  Run automatically at the end
                  of bootstrap; keeps a file you wrote.  Then writes
                  molbuilder's example notebooks into the projects tree's
                  notebooks/examples/.  See docs/ops/installation.md
                  section 2.1
  examples        molbuilder's example notebooks written into the projects
                  tree's notebooks/examples/, the current version in place
                  of the one there, a file molbuilder does not ship left
                  alone -- `molbuilder examples`, the one subcommand here
                  that is no `envs` one.  See docs/ops/installation.md
                  section 2.1
  install <recipe>   create the env and run its whole plan.  On an env
                     that ALREADY EXISTS the create is skipped and the
                     declared conda set is installed instead, so a recipe
                     that gained a package reaches a machine that already
                     bootstrapped.  It closes ABSENCE only; a version or
                     build pin that no longer matches is `repair
                     --include-version-fix`, below.
  repair <recipe>    install packages doctor's audit reported missing --
                     the verb for an env that exists and is short of
                     something
  validate <recipe>  run post-install correctness probes
  clean <recipe>     delete build-only dirs to free disk; keeps the
                     installed binaries, so SIESTA still runs after
  bootstrap       install the missing envs, bring those there up to their
                  recipes, point this machine at this checkout, run doctor

THE TWO FLAGS THIS SCRIPT OWNS (Python's --help does not list them):

  --python <X.Y>  the python every env is built on, e.g. --python 3.12
                  (default: the python line of molbuilder/envs/host-env.txt).
                  Consumed here, never forwarded, for the
                  same reason as --gcc: recipes.py reads MOLBUILDER_PYTHON
                  at IMPORT time.  Refuses a bare major (not a pin) and
                  anything below pyproject.toml's requires-python
                  (molbuilder's real floor), so a typo
                  costs a second rather than a multi-GB solve.
                  Only affects a FRESH solve -- pair with --clean to move
                  an env that already exists.

  --gcc <X.Y>     pin the source-build toolchain, e.g. --gcc 14.3.
                  Equivalent to exporting MOLBUILDER_GCC, except that
                  the flag shape-checks the value (a wildcard like
                  '14.*' must go through the variable).
                  Consumed here, never forwarded: recipes.py reads
                  MOLBUILDER_GCC at IMPORT time, so a Python-side
                  option would arrive after the value it must change
                  was already frozen.
                  Only affects a FRESH solve -- an env that already
                  exists keeps the compiler it was built with, so pair
                  it with --clean to change one:
                      ... install <recipe> --clean --gcc 14.3
                  Valid on install and on bootstrap (the latter because
                  --include-source-builds compiles SIESTA).

TWO FLAGS THIS SCRIPT READS AND ALSO FORWARDS:

  --yes / -y      skips this script's own env-manager confirmation as
                  well as Python's prompts.
  --dry-run       on `bootstrap`, this script REFUSES rather than
                  creating the host env: the flag promises not to
                  install, and the host-env create happens before the
                  Python layer that honours it.  Planning needs that env
                  (the planner runs inside it), so run `bootstrap --yes`
                  once first.

Two equivalent entry points (use whichever you prefer):

  (a) This shim:
        bash scripts/install-env.sh <subcommand> [flags]

  (b) The molbuilder command bootstrap puts in ~/.local/bin
      (docs/ops/installation.md § 4):
        molbuilder envs <subcommand> [flags]

  (Note: molbuilder is NOT pip-installed into the host env.  The
  molbuilder command runs the host env's own Python, which finds
  molbuilder through the path file ``bootstrap`` writes into the env,
  molbuilder-source.pth, naming this checkout (docs/ops/deployment.md
  section 0), and hands it the package manager bootstrap found, as
  this shim does.  The shim sets PYTHONPATH itself, so it works before
  bootstrap has run.)

  Equivalent EXCEPT for what only the shim does.  ``--gcc`` and
  ``--python`` it consumes (they must be set before Python imports the
  recipes); on path (b), export MOLBUILDER_GCC=<X.Y> or
  MOLBUILDER_PYTHON=<X.Y> before the command instead.  And ``bootstrap
  --clean`` rebuilds the host env only through the shim -- molbuilder
  runs from that env -- refused while a molbuilder server runs from it.

Environment variables:
  MOLBUILDER_CHANNELS            comma-separated channels every env's
                                 conda commands pass, overriding
                                 .condarc.  Leave unset to respect
                                 ~/.condarc (recommended on HPC nodes
                                 with site-configured mirrors).
                                 Falls back to each recipe's own
                                 channels only when .condarc has NO
                                 channels configured
                                 (docs/ops/env-framework.md § 3.5).
  MOLBUILDER_DEBUG_CHANNELS      when set, echo the raw output of
                                 ``<mgr> config --get channels`` so you
                                 can verify how the bootstrap probed
                                 your .condarc.  Useful when a host-env
                                 create silently fell back to
                                 ``-c conda-forge``.
  MOLBUILDER_BUILD_JOBS          source-build recipes: cap build
                                 concurrency (default: min(nproc, 8)).
  MOLBUILDER_CUDA_CC             siesta-gpu: force CUDA compute
                                 capability (e.g. 8.0) when nvidia-smi
                                 is unavailable.
  MOLBUILDER_SYSROOT             source-build recipes: which glibc the
                                 toolchain COMPILES AGAINST (default
                                 2.17).  Not the compiler version -- the
                                 floor of C-library symbols the built
                                 binaries will demand from the host at
                                 runtime.  glibc is backward but not
                                 forward compatible, so this must be <=
                                 the glibc of every node the result will
                                 RUN on; 2.17 is conda-forge's floor and
                                 runs everywhere.  Raise it only if a
                                 dependency demands it and you know your
                                 cluster is uniformly newer.  Preflight
                                 verifies the resulting env against this
                                 host and refuses a build that would
                                 produce unrunnable binaries.
                                 Pair with --clean to change an env that
                                 already exists.
  MOLBUILDER_PYTHON              the python EVERY env is built on (default:
                                 host-env.txt's python line).  A minor version
                                 -- conda reads a bare
                                 "3" as "3.*", which is not a pin.  Floor is
                                 pyproject.toml's requires-python;
                                 the --python flag refuses below it before the
                                 solver runs.  EVERY env, with no
                                 exception: a job runs its monitor, its
                                 ending reader and its finish on the
                                 activated env's own python, and a job whose
                                 env holds none stops at its first check,
                                 before anything runs.
                                 Equivalent to the --python <X.Y> flag.
  MOLBUILDER_GCC                 source-build recipes: which
                                 gcc/gxx/gfortran_linux-64 to install.
                                 Default 14.3 -- a MINOR-version pin,
                                 because gcc 14.4's gfortran
                                 miscompiles SIESTA's kpoint_t.F90 and
                                 the SIESTA link then fails with
                                 ``undefined reference to
                                 `process_k_cell_'``.  CUDA pairing
                                 also constrains it: CUDA 12.0-12.7
                                 wants <= 13, CUDA 11.x wants <= 11.
                                 Equivalent to the --gcc <X.Y> flag.

.condarc / pip config:
  Every env's conda commands respect ~/.condarc by default -- if you
  have channels configured (likely via Miniforge defaults or
  ``conda config --add channels ...``), no ``-c`` flag is added.
  pip's user config (~/.pip/pip.conf) is always respected (the env
  manager doesn't intercept pip).  See "Environment variables" above
  for explicit overrides.
EOF
}

# ---- env-manager autodetect (mamba > conda) ------------------------------

ENV_MGR=""
# Common install-prefix list, searched in order.  Covers Miniforge
# (recommended), Mambaforge (legacy), Miniconda, Anaconda, and a
# few generic /opt layouts seen on HPC.  Picked up here so the
# script Just Works without the user having to set MAMBA_EXE /
# CONDA_EXE by hand -- many setups install conda as a SHELL FUNCTION
# via .bashrc (so ``command -v conda`` only sees it in interactive
# shells) while the underlying ``~/miniconda3/bin/conda`` binary
# is NOT on PATH for sub-shells / non-interactive scripts.
_CONDA_PREFIX_CANDIDATES=(
    "$HOME/miniforge3"
    "$HOME/miniforge"
    "$HOME/mambaforge"
    "$HOME/miniconda3"
    "$HOME/anaconda3"
    "$HOME/conda"
    "/opt/miniforge3"
    "/opt/miniforge"
    "/opt/mambaforge"
    "/opt/miniconda3"
    "/opt/anaconda3"
    "/opt/conda"
    "/usr/local/miniforge3"
    "/usr/local/miniconda3"
)

_CONDA_PROBE_LOG=()

_record_probe() {
    _CONDA_PROBE_LOG+=("$1")
}

detect_env_mgr() {
    [[ -n "${ENV_MGR}" ]] && return 0
    # 1. Already on PATH? -- works when the user runs the script
    #    from inside a shell where conda init has injected PATH.
    #    Use ``type -P`` rather than ``command -v``: -P matches only
    #    executable FILES on PATH, never shell functions or aliases.
    #    Defends against the case where the user has ``conda`` /
    #    ``mamba`` defined as exported shell functions but no binary
    #    on PATH -- ``command -v`` would return the function body
    #    string and downstream calls would fail with bizarre errors.
    local _p
    for candidate in mamba micromamba conda; do
        _p="$(type -P "${candidate}" 2>/dev/null || true)"
        if [[ -n "${_p}" && -x "${_p}" ]]; then
            ENV_MGR="${_p}"
            _record_probe "PATH: found ${candidate} at ${ENV_MGR}"
            return 0
        fi
        _record_probe "PATH: ${candidate} not found"
    done
    # 2. Activation-hook env vars (set by ``conda activate`` or by
    #    sourcing conda.sh).  Available even when conda is exposed
    #    only as a shell function in the parent shell.
    for var in MAMBA_EXE CONDA_EXE; do
        local v="${!var:-}"
        if [[ -n "${v}" && -x "${v}" ]]; then
            ENV_MGR="${v}"
            _record_probe "env: \$${var} -> ${v}"
            return 0
        fi
        _record_probe "env: \$${var} = ${v:-(unset)} (not executable)"
    done
    # 3. CONDA_PREFIX -- set when an env (any env, including base)
    #    is currently activated.  Walk up to find the install root
    #    (CONDA_PREFIX of a non-base env is ``<root>/envs/<name>``;
    #    of base it's ``<root>``).
    if [[ -n "${CONDA_PREFIX:-}" ]]; then
        # Bounded walk so a deeply-nested CONDA_PREFIX can't run forever.
        # 6 levels is enough to cover ``<root>/envs/<name>/<subdir>...``
        # plus whatever the user nests above the install root.
        local p="${CONDA_PREFIX}"
        local _i
        for _i in 1 2 3 4 5 6; do
            for mgr in mamba micromamba conda; do
                if [[ -x "${p}/bin/${mgr}" ]]; then
                    ENV_MGR="${p}/bin/${mgr}"
                    _record_probe "CONDA_PREFIX walk: found ${ENV_MGR}"
                    return 0
                fi
            done
            [[ "${p}" == "/" ]] && break
            p="$(dirname "${p}")"
        done
        _record_probe "CONDA_PREFIX=${CONDA_PREFIX}: no mamba/conda found above"
    fi
    # 4. Probe common install locations on disk.  This catches the
    #    very common "``conda`` is a shell function in .bashrc but
    #    ``~/miniconda3/bin/`` isn't on PATH for sub-shells" setup.
    for prefix in "${_CONDA_PREFIX_CANDIDATES[@]}"; do
        for mgr in mamba micromamba conda; do
            if [[ -x "${prefix}/bin/${mgr}" ]]; then
                ENV_MGR="${prefix}/bin/${mgr}"
                _record_probe "disk: found ${ENV_MGR}"
                return 0
            fi
        done
    done
    _record_probe "disk: checked ${#_CONDA_PREFIX_CANDIDATES[@]} common prefixes, none had a mamba or conda binary"
    return 1
}

# Does this verb CREATE or CHANGE an env with the chosen manager?
#
# Only those care which conda was picked -- that is what the confirmation below
# is for ("you have an old ~/anaconda3 beside the Miniforge you meant").  For a
# verb that only READS (doctor, list, validate) or that installs packages into
# an env that already exists and is non-interactive by its own design (repair),
# the prompt was pure friction -- and worse than friction in a non-TTY, where
# `require_conda` exited 2 with "pass --yes to skip" and those four verbs
# DEFINE NO --yes OPTION, so the remedy it printed was rejected by click
# (measured 2026-09-12: `install-env.sh doctor </dev/null` -> "no TTY for
# confirmation"; `doctor --yes` -> "Error: No such option '--yes'").  The
# canonical entry point could not run a health check in CI at all, while
# `cmd_doctor` advertised itself as being for exactly that.
#
# Read-only verbs now proceed with the detected manager and NO flag, which is
# what a CI health check should need.  `bootstrap` and `install` still confirm,
# and both accept --yes, so the message below stays true wherever it is reached.
_verb_changes_envs() {
    case "${1:-}" in
        bootstrap|install) return 0 ;;
        *)                 return 1 ;;
    esac
}

require_conda() {
    if ! detect_env_mgr; then
        cat >&2 <<EOF
Error: no conda-compatible package manager was found, so this command
cannot run.  Load it in this shell -- on Sol, \`module load mamba\` --
and run this again.

What the script checked, in order:

EOF
        for line in "${_CONDA_PROBE_LOG[@]}"; do
            echo "  - ${line}" >&2
        done
        cat >&2 <<EOF

If conda/mamba lives somewhere not in that list, point the script
at it explicitly:

    CONDA_EXE=/path/to/conda ${LAUNCHER_TYPED} ${ORIGINAL_ARGS[*]:-bootstrap --yes}

If conda/mamba is not installed at all, install Miniforge,
Miniconda, or your site's conda distribution by hand first, then
re-run.  See docs/ops/installation.md for links.
EOF
        exit 2
    fi
    if [[ -z "${_ENV_MGR_BANNERED:-}" ]]; then
        echo "[molbuilder] env manager detected: ${ENV_MGR}" >&2
        if [[ "${AUTO_YES}" -eq 0 ]] && _verb_changes_envs "${1:-}"; then
            # User-facing confirmation.  Lets the user catch the case
            # where the script picked a different mamba/conda than
            # they intended (e.g. an old Anaconda install lingering
            # in ~/anaconda3 alongside a newer Miniforge they meant
            # to use).  --yes / -y in ORIGINAL_ARGS skips this prompt.
            # Probe /dev/tty BEFORE attempting read.  Don't put
            # 2>/dev/null on the read itself: bash's ``read -p
            # PROMPT`` writes the prompt to STDERR, so the redirect
            # silences the prompt too -- the user then sees nothing
            # and waits forever, with no idea the script is asking
            # for input.  (User-confirmed 2026-06-24: "running
            # without the --yes end up with stucking for ever and
            # no fucking message at all".)
            # TRY TO OPEN IT.  ``[ -r /dev/tty ]`` tests the device
            # node's PERMISSIONS, which are rw for everyone -- it is
            # true even when the process has no controlling terminal,
            # and the open then fails with ENXIO ("No such device or
            # address").  So this guard passed and the read below died
            # with a raw bash error in exactly the cases it was written
            # to catch: batch jobs, cron, nohup, CI, `env -i`.  Only an
            # open answers "is there a terminal I can prompt on".
            if ! (exec 3</dev/tty) 2>/dev/null; then
                echo "[molbuilder] no TTY for confirmation; pass --yes to skip." >&2
                exit 2
            fi
            read -r -p "[molbuilder] use this env manager? [Y/n] " _ans </dev/tty
            case "${_ans}" in
                ""|y|Y|yes|YES|Yes) ;;
                *)
                    # exit 2, not 0: this is a refusal, and 0 is documented
                    # as OK.  A batch wrapper checking $? treated an abort
                    # as a successful install and never installed anything.
                    echo "[molbuilder] aborted by user." >&2
                    echo "[molbuilder] tip: set CONDA_EXE or MAMBA_EXE to pin the env manager:" >&2
                    echo "    CONDA_EXE=/path/to/conda bash $0 ${ORIGINAL_ARGS[*]:-bootstrap --yes}" >&2
                    exit 2
                    ;;
            esac
        fi
        _ENV_MGR_BANNERED=1
    fi
}

# ---- host-env package list (chicken-and-egg solver) ----------------------
#
# ONE LIST, molbuilder/envs/host-env.txt, which recipes.py reads too
# (docs/ops/env-framework.md § 3.4, § 8): the host env's channels and
# packages and the python every env is built on.  Read here because this
# list creates the host env BEFORE any python exists to read a recipe.
# `--python` / MOLBUILDER_PYTHON, parsed above, overrides the file's python
# line.  The file's own header states its four kinds of line.

HOST_ENV_FILE="${REPO_ROOT}/molbuilder/envs/host-env.txt"
HOST_PYTHON=""
HOST_CHANNELS=()
HOST_CONDA_PACKAGES=()
HOST_PIP_PACKAGES=()
if [[ ! -r "${HOST_ENV_FILE}" ]]; then
    echo "[molbuilder] cannot read ${HOST_ENV_FILE}, the host env's package list" >&2
    exit 1
fi
while read -r _kind _value _reason || [[ -n "${_kind:-}" ]]; do
    case "${_kind:-}" in
        ""|\#*) ;;
        python)  HOST_PYTHON="${_value}" ;;
        channel) HOST_CHANNELS+=("${_value}") ;;
        conda)   HOST_CONDA_PACKAGES+=("${_value}") ;;
        pip)     HOST_PIP_PACKAGES+=("${_value}") ;;
        *)  echo "[molbuilder] ${HOST_ENV_FILE}: '${_kind}' is not python," \
                 "channel, conda or pip" >&2
            exit 1 ;;
    esac
done < "${HOST_ENV_FILE}"
if [[ -z "${HOST_PYTHON}" ]]; then
    echo "[molbuilder] ${HOST_ENV_FILE} states no python line" >&2
    exit 1
fi
HOST_CONDA_PACKAGES=("python=${MOLBUILDER_PYTHON:-${HOST_PYTHON}}"
                     ${HOST_CONDA_PACKAGES[@]+"${HOST_CONDA_PACKAGES[@]}"})

# THE CHANNEL RULE'S VALUES -- one file, read here and by
# `molbuilder/envs/install.py` (`channel_args`), which every engine env's
# conda command asks (docs/ops/env-framework.md § 3.5).
CHANNEL_RULE_FILE="${REPO_ROOT}/molbuilder/envs/channels.txt"
CHANNEL_OVERRIDE=""
CHANNEL_STOCK=()
CHANNEL_ALONE=()
if [[ ! -r "${CHANNEL_RULE_FILE}" ]]; then
    echo "[molbuilder] cannot read ${CHANNEL_RULE_FILE}, the channel rule's" \
         "values" >&2
    exit 1
fi
while read -r _kind _rest || [[ -n "${_kind:-}" ]]; do
    case "${_kind:-}" in
        ""|\#*) ;;
        override) CHANNEL_OVERRIDE="${_rest}" ;;
        stock)    read -r -a CHANNEL_STOCK <<< "${_rest}" ;;
        alone)    read -r -a CHANNEL_ALONE <<< "${_rest}" ;;
        *)  echo "[molbuilder] ${CHANNEL_RULE_FILE}: '${_kind}' is not" \
                 "override, stock or alone" >&2
            exit 1 ;;
    esac
done < "${CHANNEL_RULE_FILE}"

host_env_exists() {
    # Parse ``<mgr> env list`` robustly across conda / mamba (2 header
    # lines starting with ``#``) and micromamba (3 header lines: a column
    # header + a ─-rule separator): skip blank lines and header/separator
    # lines, then compare column 1 (the env name).
    #
    # ONE awk, no pipe into grep.  ``grep -q`` exits on its first match, and
    # under ``set -o pipefail`` the pipeline then reports awk's SIGPIPE (141)
    # as its own status -- which reads as "env missing" for an env that is
    # right there.  The name is also DATA, not a pattern: ``grep -x
    # "${HOST_ENV}"`` treated the name as a regex -- `mb.dev`, when the name
    # could be chosen, matched an env called `mbxdev` and the shim would then
    # dispatch into the wrong env's python.
    "${ENV_MGR}" env list 2>/dev/null \
        | awk -v name="${HOST_ENV}" '
            NF && $1 !~ /^(#|─|Name$)/ && $1 == name { found = 1 }
            END { exit(found ? 0 : 1) }
        '
}

resolve_host_env_channels() {
    # Respect the user's ~/.condarc.  On HPC nodes the user (or the
    # site admin) typically has channels + channel_priority configured
    # already -- often pointing at an internal mirror or pinning a
    # specific channel order for license/security reasons.  Our pre-
    # 2026-06-25 behavior always prepended ``-c conda-forge`` to the
    # create command, which overrode that order silently.
    #
    # THE ONE RULE FOR EVERY ENV (docs/ops/env-framework.md § 3.5): this is
    # its host-env half, the one Python cannot run yet; `install.channel_args`
    # is the rest.  Resolution order (first hit wins):
    #   1. MOLBUILDER_CHANNELS env var (explicit user
    #      override; comma-separated, e.g. "site-mirror,conda-forge").
    #   2. ~/.condarc-configured channels (probed via
    #      ``<mgr> config --get channels``).  If the user has a channel
    #      listed other than conda's stock ``defaults``, we pass NO ``-c``
    #      flag and let .condarc drive the resolve.
    #   3. Otherwise conda-forge alone, at strict priority (covers a stock
    #      conda, whose ``defaults`` carries none of our scientific stack --
    #      channels.txt's `stock` line; the user, 2026-12-16).
    HOST_ENV_CHANNEL_ARGS=()
    if [[ -n "${!CHANNEL_OVERRIDE:-}" ]]; then
        local _chs
        IFS=',' read -r -a _chs <<< "${!CHANNEL_OVERRIDE}"
        for _ch in "${_chs[@]}"; do
            # TRIMMED, as `install.channel_args` reads the same variable.
            _ch="${_ch#"${_ch%%[![:space:]]*}"}"
            _ch="${_ch%"${_ch##*[![:space:]]}"}"
            [[ -n "${_ch}" ]] && HOST_ENV_CHANNEL_ARGS+=(-c "${_ch}")
        done
        echo "[molbuilder] channels from ${CHANNEL_OVERRIDE}:" \
             "${_chs[*]}" >&2
        return 0
    fi
    local _raw _configured
    _raw="$("${ENV_MGR}" config --get channels 2>/dev/null || true)"
    if [[ -n "${MOLBUILDER_DEBUG_CHANNELS:-}" ]]; then
        # Surface the raw probe output so HPC users can verify what
        # ``<mgr> config --get channels`` actually emitted -- mamba's
        # and conda's formats have varied across versions, and a
        # silently-wrong probe would read as no configuration -- the host
        # env's own channels alone -- without telling the user their
        # ``.condarc`` was misread.
        echo "[molbuilder] DEBUG: raw '<${ENV_MGR}> config --get channels' output:" >&2
        if [[ -z "${_raw}" ]]; then
            echo "[molbuilder] DEBUG: (empty)" >&2
        else
            printf '[molbuilder] DEBUG: | %s\n' "${_raw}" >&2 \
                || true  # printf can fail on weird input; don't abort
        fi
    fi
    # Take the QUOTED channel name, not the last field.  conda prints
    #     --add channels 'conda-forge'   # highest priority
    # so ``print $NF`` returned the word "priority" from the trailing
    # comment -- the banner below read "respecting user's .condarc
    # channels: priority priority", which is the one line an HPC user
    # checks to confirm their site mirror was honoured.
    _configured="$(echo "${_raw}" \
                  | awk -F"'" '/--add channels/ {print $2}' \
                  | tr '\n' ' ')"
    # CONDA'S STOCK LIST IS NO CONFIGURATION: listed alone, it carries none
    # of the stack (channels.txt, `stock`).
    local _own=() _c _s _is_stock
    for _c in ${_configured}; do
        _is_stock=""
        for _s in ${CHANNEL_STOCK[@]+"${CHANNEL_STOCK[@]}"}; do
            [[ "${_c}" == "${_s}" ]] && _is_stock=1
        done
        [[ -z "${_is_stock}" ]] && _own+=("${_c}")
    done
    if [[ ${#_own[@]} -gt 0 ]]; then
        echo "[molbuilder] respecting user's .condarc channels:" \
             "${_configured}" >&2
        # Leave HOST_ENV_CHANNEL_ARGS empty -- let .condarc + the env
        # manager's channel_priority setting handle ordering.
        return 0
    fi
    for _c in ${HOST_CHANNELS[@]+"${HOST_CHANNELS[@]}"}; do
        HOST_ENV_CHANNEL_ARGS+=(-c "${_c}")
    done
    HOST_ENV_CHANNEL_ARGS+=(${CHANNEL_ALONE[@]+"${CHANNEL_ALONE[@]}"})
    echo "[molbuilder] no channels configured in .condarc beyond conda's" \
         "stock ones (${CHANNEL_STOCK[*]}); the host env's own alone, at" \
         "strict priority: ${HOST_CHANNELS[*]}" >&2
}

_env_python_not_found() {
    # The ONE place that says what the resolver tried and what to do about it.
    # Both callers used to spell this themselves, and they had drifted: one
    # still advertised a third strategy that no longer exists, and the other
    # led with ``env remove -n <host env> -y``.
    #
    # That remedy is the reason this is one function and not two messages.
    # _resolve_env_python fails when the MANAGER could not answer, which is
    # not the same as the env being broken -- a registry the manager cannot
    # read right now fails identically -- so a printed ``env remove -y`` can
    # destroy a healthy env on a wrong diagnosis (installation.md M5).  What
    # is printed first is therefore the LOOK, and the reinstall is named only
    # as what to do once the user has confirmed the env really is broken.
    local _what="$1"
    echo "Error: cannot find python in env '${HOST_ENV}'${_what}." >&2
    echo "Asked ${ENV_MGR} two ways, neither answered:" >&2
    echo "  1. ${ENV_MGR} env list  (match by name)" >&2
    echo "  2. ${ENV_MGR} info --json -> envs[]" >&2
    echo "" >&2
    echo "Look first -- this also fails when the manager itself cannot read" >&2
    echo "its registry, and the env is fine:" >&2
    echo "    ${ENV_MGR} env list" >&2
    echo "If '${HOST_ENV}' is not listed, or is listed at a path whose" >&2
    echo "bin/python is genuinely missing, reinstall it:" >&2
    echo "    ${LAUNCHER_TYPED} bootstrap --yes" >&2
}

_resolve_env_python() {
    # Resolve the env's python binary.  Two strategies, and BOTH of them
    # ask the manager where the env is (installation.md M2):
    #
    #   1. Parse ``<mgr> env list`` -- the same registry call
    #      ``host_env_exists`` already uses.  Picks up the named env
    #      regardless of where the manager stores it (custom ``envs_dirs``,
    #      ``--prefix`` installs, a module-provided root).
    #   2. Parse ``<mgr> info --json``'s ``envs`` array (FULL env
    #      paths, not the ``envs_dirs`` search list).  Catches cases
    #      where ``env list`` output got mangled by mamba 2.x's
    #      different table layout.
    local _name="$1"
    local _prefix
    # Strategy 1: env list.  Last column is the prefix path; name is
    # column 1 (active env's ``*`` marker is column 2 -- awk's $1
    # still gets the name).
    _prefix="$("${ENV_MGR}" env list 2>/dev/null \
        | awk -v name="${_name}" 'NF && $1 == name {print $NF}' \
        | head -n 1)"
    if [[ -n "${_prefix}" && -x "${_prefix}/bin/python" ]]; then
        echo "${_prefix}/bin/python"
        return 0
    fi
    # Strategy 2: info --json -> envs array (full paths).  Match by
    # basename so a customised env layout still resolves.
    _prefix="$("${ENV_MGR}" info --json 2>/dev/null \
        | awk '/"envs":/{flag=1;next} flag && /]/{flag=0} flag' \
        | tr -d '",' \
        | awk -v name="${_name}" '{
            n = split($1, parts, "/");
            if (parts[n] == name) { print $1; exit }
        }')"
    if [[ -n "${_prefix}" && -x "${_prefix}/bin/python" ]]; then
        echo "${_prefix}/bin/python"
        return 0
    fi
    # NO THIRD STRATEGY.  What stood here derived
    # ``<manager root>/envs/<name>/bin/python`` from ENV_MGR's own path, and
    # guessed at ``$HOME/.conda/envs`` besides.  The binary's location says
    # where the MANAGER is installed, not where it keeps envs -- and on the
    # machines that matters for (a module-provided mamba, a wrapper on PATH)
    # the two are nowhere near each other (docs/ops/installation.md, M2).
    # Both strategies above ask the manager, in two different ways; if neither
    # answers, the env genuinely is not there and the caller says so.
    return 1
}

create_host_env() {
    resolve_host_env_channels
    echo "[molbuilder] creating host env '${HOST_ENV}' (~2 min)" >&2
    # ``${a[@]+"${a[@]}"}`` -- the same empty-array guard the arg parser
    # below explains.  This array is DELIBERATELY empty whenever .condarc
    # has channels (the common path), so on a bash < 4.4 login node -- which
    # the guard below says some HPC sites still ship -- the bare expansion
    # aborted `create_host_env` under ``set -u``: bootstrap failing at the
    # one step this script exists to perform.
    "${ENV_MGR}" create -n "${HOST_ENV}" \
        ${HOST_ENV_CHANNEL_ARGS[@]+"${HOST_ENV_CHANNEL_ARGS[@]}"} \
        --yes "${HOST_CONDA_PACKAGES[@]}"
    if [[ ${#HOST_PIP_PACKAGES[@]} -gt 0 ]]; then
        # Call the env's python directly instead of ``mamba run``.
        # Some mambas' ``run`` (1.x; Sol's 2.9.0 module too) generates a shell stub
        # that uses ``exec -- "$@"`` which fails on shells where
        # ``exec`` doesn't accept ``--`` (most bash, dash); the user
        # sees ``line 5: exec: --: invalid option`` and the pip step
        # aborts.  Direct invocation bypasses the buggy stub and
        # writes to the env's own site-packages.  pip's user config
        # (~/.pip/pip.conf, ~/.config/pip/pip.conf) is respected
        # transparently -- internal PyPI mirrors / index-url
        # overrides apply unchanged.
        local _py
        if ! _py="$(_resolve_env_python "${HOST_ENV}")"; then
            _env_python_not_found " after create"
            exit 1
        fi
        echo "[molbuilder] pip-installing host-env extras: ${HOST_PIP_PACKAGES[*]}" >&2
        echo "[molbuilder] using ${_py}" >&2
        # ``|| true`` plus an explicit-rc check so a pip failure on
        # OPTIONAL extras doesn't kill the bootstrap.  Both
        # PeptideBuilder and pubchempy are UI-only conveniences;
        # the env is usable without them.
        if "${_py}" -m pip install "${HOST_PIP_PACKAGES[@]}"; then
            : # ok
        else
            echo "" >&2
            echo "[molbuilder] WARNING: pip install failed for the optional" >&2
            echo "[molbuilder] extras (${HOST_PIP_PACKAGES[*]}).  The host env" >&2
            echo "[molbuilder] is usable; you'll lose only the UI's peptide-" >&2
            echo "[molbuilder] builder + PubChem-lookup features until the" >&2
            echo "[molbuilder] repair that installs them:" >&2
            echo "[molbuilder]   ${LAUNCHER_TYPED} repair molbuilder --include-optional" >&2
            echo "[molbuilder] continuing bootstrap..." >&2
        fi
    fi
    echo "[molbuilder] host env '${HOST_ENV}' ready" >&2
}

_MB_HOST_ENV_REMOVED=0

_mb_host_rebuild_failed() {
    # Fires only in the window where the env is gone and the rebuild has not
    # finished.  A failed `env remove` leaves the env intact, so the flag is
    # still 0 and this says nothing -- conda's own error is the whole story.
    [[ "${_MB_HOST_ENV_REMOVED}" -eq 1 ]] || return 0
    echo "" >&2
    echo "[molbuilder] ================================================" >&2
    echo "[molbuilder] THE HOST ENV WAS REMOVED AND THE REBUILD FAILED." >&2
    echo "[molbuilder] There is no '${HOST_ENV}' env on this machine now." >&2
    echo "[molbuilder] Recreate it with:" >&2
    echo "[molbuilder]     ${LAUNCHER_TYPED} bootstrap --yes" >&2
    echo "[molbuilder] ================================================" >&2
}

recreate_host_env() {
    # `bootstrap --clean` for the HOST env.  Python cannot do this one:
    # `dispatch` below runs <host env>/bin/python, so the Python layer would be
    # removing the prefix its own interpreter lives in -- `installation.md` M5,
    # which is why `install --clean` refuses it outright.  This shell is not in
    # that env; ${ENV_MGR} is the manager's own binary, and `env remove` here is
    # an ordinary conda command.
    #
    # THE WINDOW IS REAL AND IS NAMED.  Between the remove and the create there
    # is no host env, so a create that fails leaves the machine without one.
    # The recovery is one command and it is printed BEFORE the removal, not
    # after it fails.
    # NOT UNDER A RUNNING SERVER (docs/ops/installation.md § 2): it runs from
    # this env, and the removal would take the env from under it.  Its own
    # `serve status` says whether one runs: 0 answering, 4 up and not
    # answering, 3 none.
    local _py _serving=3 _said="" _line
    if _py="$(_resolve_env_python "${HOST_ENV}" 2>/dev/null)"; then
        _serving=0
        _said="$(PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
            "${_py}" -m molbuilder serve status 2>&1)" || _serving=$?
    fi
    if [[ "${_serving}" -eq 0 || "${_serving}" -eq 4 ]]; then
        echo "[molbuilder] --clean refused: a molbuilder server runs from the" \
             "host env '${HOST_ENV}', and removing the env would remove it" \
             "from under the server:" >&2
        while IFS= read -r _line; do
            echo "[molbuilder]   ${_line}" >&2
        done <<< "${_said}"
        echo "[molbuilder] Stop each one -- \`molbuilder serve stop --port\`" \
             "and its port above -- then run this again.  Nothing was" \
             "removed." >&2
        exit 2
    fi
    echo "" >&2
    echo "[molbuilder] --clean: rebuilding the host env '${HOST_ENV}'." >&2
    echo "[molbuilder] Everything in it that is not in the recipe goes --" >&2
    echo "[molbuilder] including any pip extras you installed by hand" >&2
    echo "[molbuilder] (playwright, node, ...).  Put them back with" >&2
    echo "[molbuilder]   ${LAUNCHER_TYPED} install molbuilder --with-dev-tools --yes" >&2
    echo "[molbuilder] If the create after the removal fails, re-run:" >&2
    echo "[molbuilder]     ${LAUNCHER_TYPED} bootstrap --yes" >&2
    echo "" >&2
    if [[ "${AUTO_YES}" -eq 0 ]]; then
        if ! (exec 3</dev/tty) 2>/dev/null; then
            echo "[molbuilder] no TTY to confirm --clean; pass --yes." >&2
            exit 2
        fi
        # `|| _ans=""` -- under `set -e` a bare `read` returning 1 on EOF
        # (Ctrl-D) kills the script before the `case`, so the "nothing was
        # removed" line never printed and the exit was a bare 1.  An empty
        # answer falls to the default arm, which is the refusal.
        read -r -p "[molbuilder] remove and rebuild '${HOST_ENV}'? [y/N] " \
            _ans </dev/tty || _ans=""
        case "${_ans}" in
            y|Y|yes|YES|Yes) ;;
            *) echo "[molbuilder] aborted by user; nothing was removed." >&2
               exit 2 ;;
        esac
    fi
    echo "[molbuilder] removing host env '${HOST_ENV}'" >&2
    # A TRAP, BECAUSE THE WARNING HAS TO ARRIVE WHEN IT MATTERS.  Between the
    # remove and the create there is no host env, and `set -e` propagates a
    # failed create with conda's own message and nothing of ours -- the
    # recovery line printed above it is by then separated from the failure by
    # the whole solver transcript.  Measured 2026-09-18 with a forced-failing
    # create: exit 1, and not one line from this script.
    _MB_HOST_ENV_REMOVED=0
    trap _mb_host_rebuild_failed EXIT
    "${ENV_MGR}" env remove -n "${HOST_ENV}" -y
    _MB_HOST_ENV_REMOVED=1
    create_host_env
    _MB_HOST_ENV_REMOVED=0
    trap - EXIT
}


# ---- dispatch (1:1 with `molbuilder ...`) --------------------------------
#
# "$@" is the molbuilder command as forwarded: ``envs <subcommand> ...`` for
# every `envs` verb, ``examples`` for the one top-level command the shim
# offers.  Bypasses ``mamba run`` and calls the host env's python directly.
# Why: some mambas' ``run`` (1.x; Sol's 2.9.0 module too) generate a shell stub that uses
# ``exec -- "$@"`` -- bash's exec builtin rejects ``--`` with
# ``line 5: exec: --: invalid option`` and the whole dispatch dies.
# Calling the env's own python by its path avoids the buggy stub, and is
# the one Python M6 allows (docs/ops/installation.md): never a bare
# ``python``, which activation does not put first on PATH.  It needs no
# activate.d hooks (they only set up shell PATH / LD_LIBRARY_PATH that this
# invocation doesn't need).
#
# PYTHONPATH=$REPO_ROOT so ``-m molbuilder`` finds the package
# regardless of the user's CWD (molbuilder is intentionally not
# pip-installed into the host env).

dispatch() {
    local _py
    if ! _py="$(_resolve_env_python "${HOST_ENV}")"; then
        _env_python_not_found ""
        exit 1
    fi
    # HAND THE RESOLVED MANAGER DOWN.  ``detect_env_mgr`` probes four
    # ways -- PATH, $MAMBA_EXE/$CONDA_EXE, a $CONDA_PREFIX walk, and
    # common install roots on disk -- precisely because ``conda`` is
    # often a shell function with its bin dir absent from a sub-shell's
    # PATH.  The Python side re-derives the binary in
    # ``diagnostics._find_conda_binary``, which probes ONLY PATH and
    # then $MAMBA_EXE / $CONDA_EXE.  Without this export the shim would
    # find conda, create the host env with it, and then hand off to a
    # Python process that cannot find conda at all -- detection
    # succeeding and execution failing, on the very setup the disk
    # probe exists to rescue.
    #
    # Export the variable matching the manager we actually resolved, so
    # the child agrees with the parent rather than searching again.
    # Only set when unset: an operator who exported one deliberately
    # keeps their choice (and if it were already set, probe step 2
    # would have selected it anyway).
    local _mgr_var="CONDA_EXE"
    case "$(basename "${ENV_MGR}")" in
        mamba|micromamba) _mgr_var="MAMBA_EXE" ;;
    esac
    if [[ -z "${!_mgr_var:-}" ]]; then
        export "${_mgr_var}=${ENV_MGR}"
    fi

    PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    MOLBUILDER_REPO_ROOT="${REPO_ROOT}" \
        "${_py}" -m molbuilder "$@"
}

# ---- main ----------------------------------------------------------------

# State machine, encoded in this dispatcher:
#
#                       ┌─────────────────────────────┐
#                       │   ENTRY (any subcommand)    │
#                       └────────────┬────────────────┘
#                                    │
#                          require_conda
#                          (probe → confirm unless --yes;
#                           fail → exit 2 with probe log)
#                                    │
#               ┌────────────────────┴────────────────────┐
#               │                                         │
#         subcmd = "bootstrap"                  any other subcmd
#               │                                         │
#       host env missing? ───── yes ──→ create        host env missing?
#               │ no                       │              │ yes
#               ▼                          ▼              ▼
#                              dispatch "$@"     error: run bootstrap first
#                              (PYTHONPATH set)
#
# The only auto-creation point is bootstrap.  Every other subcommand
# expects the host env to already exist -- if it doesn't, the user's
# next step is bootstrap, not "copy this conda block."

if [[ $# -eq 0 ]]; then
    cat <<EOF >&2
No subcommand given.  First-time install on a fresh machine?

    ${LAUNCHER_TYPED} bootstrap --yes

Full usage below.
EOF
    echo "" >&2
    usage >&2
    exit 2
fi

# Scan args for --yes / -y so the env-manager confirm in require_conda
# (and any other prompt the shim owns) skips when CI / HPC batch is
# already passing the flag, and for --dry-run so the bootstrap branch
# below can refuse to install.  Neither is stripped -- both forward
# verbatim to the Python layer too.
for _a in "$@"; do
    case "${_a}" in
        --yes|-y)  AUTO_YES=1 ;;
        # A PLAN IS NOT A CHANGE.  `--dry-run` and `--check` install nothing --
        # the first prints the plan, the second is a doctor report -- and
        # `env-framework.md` § 8 reserves the manager confirmation for the
        # verbs that CHANGE an env, because what it exists to catch is an old
        # ~/anaconda3 being picked to CREATE something with.  Without this all
        # three read-only forms exited 2 in any non-TTY with "no TTY for
        # confirmation": measured 2026-09-17 on `install <r> --dry-run`,
        # `install <r> --check` and `bootstrap --dry-run`, which is every way
        # CI or a pipe would ask this program what it would do.  The detected
        # manager is still ANNOUNCED on the line above, so nothing is hidden.
        --dry-run) MB_DRY_RUN=1; MB_NO_ACTION=1 ;;
        --check)   MB_NO_ACTION=1 ;;
        --clean)   MB_CLEAN=1 ;;
        # Asking for help is not an action that needs confirming.  Without
        # this, ``install-env.sh <subcommand> --help`` stopped at the
        # env-manager prompt -- and in any non-TTY (CI, a pipe, an editor's
        # shell) exited 2 with "no TTY for confirmation" instead of printing
        # the help this file now points people at.
        #
        # MB_WANT_HELP is separate, and it is what stops ``bootstrap --help``
        # from INSTALLING.  AUTO_YES alone suppressed the confirmation and then
        # the ``bootstrap)`` arm ran on -- so on a fresh machine, asking for
        # help performed a multi-GB ``conda create``, with the prompt
        # deliberately silenced, before any help text appeared.  This file's own
        # --dry-run rationale is that "the honest answer is to say so and stop,
        # not to perform the install the flag just forbade"; --help had the
        # opposite treatment.
        --help|-h) MB_NO_ACTION=1; MB_WANT_HELP=1 ;;
    esac
done
# An invocation that changes nothing has nothing to confirm.
if [[ "${MB_NO_ACTION}" -eq 1 ]]; then
    AUTO_YES=1
fi

case "$1" in
    -h|--help|help)
        usage
        exit 0
        ;;
    bootstrap)
        # The one auto-create path.  Any flags after ``bootstrap``
        # (--yes, --include-source-builds, --dry-run, ...) forward
        # verbatim to the Python ``cmd_bootstrap`` handler.
        require_conda "$1"
        # HELP NEVER INSTALLS.  Per-verb help comes from the Python layer, which
        # lives in the host env -- so when that env is absent there is nothing
        # to ask, and creating it to answer a question about flags is the
        # opposite of what was asked.
        if [[ "${MB_WANT_HELP}" -eq 1 ]] && ! host_env_exists; then
            usage
            cat >&2 <<EOF

Note: the per-subcommand help for 'bootstrap' comes from molbuilder itself,
which runs inside the host env '${HOST_ENV}' -- and that env does not exist
yet.  Creating it to print help would be the install you did not ask for.

Create it, then ask again for the full flag list:

    ${LAUNCHER_TYPED} bootstrap --yes
    ${LAUNCHER_TYPED} bootstrap --help
EOF
            exit 0
        fi
        # --clean OWNS THE HOST ENV HERE, and only here -- and only for an
        # invocation that is actually installing.  `MB_NO_ACTION`, not
        # `MB_DRY_RUN`: --help and --check reach this line too, and both used
        # to wipe the env on the way past.
        if [[ "${MB_CLEAN}" -eq 1 && "${MB_NO_ACTION}" -eq 0 ]] \
                && host_env_exists; then
            recreate_host_env
        fi
        if ! host_env_exists; then
            # PLAN AND EXECUTE STAY SEPARATE, here too.  --dry-run says
            # "do not install", and creating the host env is the single
            # largest install in this flow (~2 min, several GB).  The
            # plan cannot be rendered without it -- the planner IS the
            # Python package that lives in that env -- so the honest
            # answer is to say so and stop, not to perform the install
            # the flag just forbade.
            if [[ "${MB_DRY_RUN}" -eq 1 ]]; then
                cat >&2 <<EOF
Error: --dry-run cannot plan before the host env '${HOST_ENV}' exists.

The plan is produced by \`molbuilder envs\` itself, which runs INSIDE that
env -- so printing it would mean creating the env first, and --dry-run
says not to install anything.

Create the host env (that step installs the same fixed package list
every time, and nothing else), then the dry run shows you the rest:

    ${LAUNCHER_TYPED} bootstrap --yes
    ${LAUNCHER_TYPED} bootstrap --dry-run
EOF
                exit 2
            fi
            create_host_env
        fi
        dispatch envs "$@"
        ;;
    *)
        # Every other subcommand needs the host env up.  No
        # auto-create here -- if the host env is missing the user
        # wants ``bootstrap``, not a silently-created skeleton env
        # that then errors halfway through their non-bootstrap
        # invocation.
        require_conda "$1"
        if ! host_env_exists; then
            cat >&2 <<EOF
Error: host env '${HOST_ENV}' does not exist.

Run this first:
    ${LAUNCHER_TYPED} bootstrap --yes
EOF
            exit 2
        fi
        # `examples` IS MOLBUILDER'S OWN TOP-LEVEL COMMAND, forwarded as typed
        # (the header's rule 3); every other subcommand is an `envs` verb.
        if [[ "$1" == examples ]]; then
            dispatch "$@"
        else
            dispatch envs "$@"
        fi
        ;;
esac
