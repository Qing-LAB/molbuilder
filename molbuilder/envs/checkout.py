"""Which checkout this machine runs molbuilder from, and the `molbuilder`
command that runs it (`ops/installation.md` § 4, `ops/deployment.md` § 0,
`ops/env-framework.md` § 6.2).

Four things name a checkout: the host env's path file, the folder this process
loaded molbuilder from, each running server's own record, and the `molbuilder`
command -- through the env whose Python it calls.  `doctor` reads all four;
`bootstrap` sets the path file and the command to the checkout it runs from.
"""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from .. import repo_root
from ..config_dir import user_bin_dir
from ..identity import MODULE
from .recipes import SOURCE_PATH_FILE


def command_file() -> Path:
    """The `molbuilder` command, in ``~/.local/bin`` (`config_dir.user_bin_dir`)."""
    return user_bin_dir() / MODULE


#: The line a shell's start file needs for the command to be found.
PATH_LINE = (f'export PATH="$HOME/{user_bin_dir().relative_to(Path.home())}'
             f':$PATH"')


def path_advice() -> str:
    """What a person is told when the command's folder is not on PATH."""
    return (f"{user_bin_dir()} is not on your PATH, so `molbuilder` is not "
            f"found by name: add this line to your shell's start file "
            f"(~/.bashrc, ~/.profile, ...) and open a new shell -- on Ubuntu, "
            f"logging in again is enough once the folder exists")


def host_python(prefix) -> Path:
    """The host env's own Python, by its path, in the env at ``prefix``
    (`ops/installation.md` M6) -- the one the command calls."""
    return Path(prefix) / "bin" / "python"


def command_text(python, manager: Optional[str]) -> str:
    """The command's text: molbuilder on ``python`` -- the host env's own --
    isolated (``-I``), so neither the folder it is typed in, ``PYTHONPATH``
    nor the user's site-packages reach it, molbuilder found through the
    env's path file alone; and ``manager``, the package manager the
    installation found, handed down where the shell names none, as the
    install script hands it to the commands it runs."""
    lines = ["#!/bin/sh",
             "# The molbuilder command: molbuilder on its host env's own Python,",
             "# isolated.  `molbuilder envs bootstrap` writes it on every run",
             "# (docs/ops/installation.md § 4)."]
    if manager:
        variable = ("MAMBA_EXE" if Path(manager).name in ("mamba", "micromamba")
                    else "CONDA_EXE")
        lines.append(f'if [ -z "${{{variable}:-}}" ]; then '
                     f'{variable}={shlex.quote(str(manager))}; '
                     f'export {variable}; fi')
    lines.append(f'exec {shlex.quote(str(python))} -I -m {MODULE} "$@"')
    return "\n".join(lines) + "\n"


def command_python(path: Optional[Path] = None) -> Optional[Path]:
    """The Python the command at ``path`` calls; ``None`` where there is no
    file, or one that is not molbuilder's command."""
    try:
        text = (path or command_file()).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    for line in text.splitlines():
        if not line.startswith("exec "):
            continue
        try:
            words = shlex.split(line)
        except ValueError:
            return None
        if words[2:5] == ["-I", "-m", MODULE]:
            return Path(words[1])
    return None


def write_command(python, manager: Optional[str]) -> None:
    """Write the command calling ``python``, executable, through the one
    writer (`persist.write_bytes`): a command half written is never run."""
    from ..persist import write_bytes
    user_bin_dir().mkdir(parents=True, exist_ok=True)
    write_bytes(command_file(), command_text(python, manager).encode("utf-8"),
                mode=0o755)


def folder_on_path() -> bool:
    """Whether the command's folder is on this process's ``PATH``."""
    want = os.path.realpath(user_bin_dir())
    return any(os.path.realpath(os.path.expanduser(entry)) == want
               for entry in os.environ.get("PATH", "").split(os.pathsep)
               if entry)


def path_file_checkout(prefix) -> Optional[str]:
    """The checkout the env at ``prefix`` finds molbuilder in, as its path
    file names it -- its first line, as Python's ``site`` reads it;
    ``None`` where it has none."""
    for found in sorted(Path(prefix).glob(
            f"lib/python3*/site-packages/{SOURCE_PATH_FILE}")):
        try:
            lines = found.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        if lines and lines[0].strip():
            return lines[0].strip()
    return None


def command_checkout(python: Optional[Path]) -> Optional[str]:
    """The checkout a command calling ``python`` reaches: the path file of
    the env that Python is; ``None`` for no command."""
    return None if python is None else path_file_checkout(python.parent.parent)


@dataclass(frozen=True)
class Checkouts:
    """Which checkout each part of this machine names; ``None`` where a part
    names none (no path file, a server with no record)."""
    path_file: Optional[str]
    this_process: str
    #: Each running server: (port, the checkout it recorded).
    servers: Tuple[Tuple[int, Optional[str]], ...]
    #: Whether a file is at the command's place, whether it is molbuilder's
    #: command, and the checkout it reaches.
    command_file_there: bool
    has_command: bool
    command: Optional[str]

    @property
    def named(self) -> Tuple[Tuple[str, Optional[str]], ...]:
        """(what, checkout) for each part, in the order doctor says them."""
        out = [("the host env's path file", self.path_file),
               ("this command", self.this_process)]
        out += [(f"the server on port {port}", where)
                for port, where in self.servers]
        if self.has_command:
            out.append(("the molbuilder command", self.command))
        return tuple(out)

    @property
    def distinct(self) -> Tuple[str, ...]:
        """The different checkouts named, in their order."""
        out: list = []
        for _what, where in self.named:
            if where is not None and where not in out:
                out.append(where)
        return tuple(out)

    @property
    def pointed(self) -> Tuple[str, ...]:
        """The different checkouts the parts `bootstrap` points name -- the
        path file, the command -- and this process's: more than one, and
        `bootstrap` from the one meant points them back."""
        out: list = []
        for where in (self.path_file, self.this_process, self.command):
            if where is not None and where not in out:
                out.append(where)
        return tuple(out)

    @property
    def servers_elsewhere(self) -> Tuple[int, ...]:
        """The servers that run another checkout than the path file names:
        each loaded its code at its start, so a restart is what moves it."""
        return tuple(port for port, where in self.servers
                     if where is not None and where != self.path_file)


def checkouts(host_prefix) -> Checkouts:
    """What the host env's path file, this process, each running server and
    the `molbuilder` command name (`ops/env-framework.md` § 6.2)."""
    from ..serve_daemon import read_checkout, running_ports
    python = command_python()
    return Checkouts(
        path_file=(path_file_checkout(host_prefix)
                   if host_prefix is not None else None),
        this_process=str(repo_root()),
        servers=tuple((port, read_checkout(port)) for port in running_ports()),
        command_file_there=command_file().exists(),
        has_command=python is not None,
        command=command_checkout(python))
