"""THE TEMPLATE FILE'S DOOR -- floor 2 (`execution/architecture.md` § 2.1,
§ 3.2, rule A16).

A calculation's parameters lie in ``<label>.template.toml`` at its root:
this module forms that name (:func:`template_filename`, :func:`template_path`)
for the writers, and reads the folder's one template (:func:`of`) for every
reader.  What a template SAYS -- the catalogue of every parameter and the
template format -- is `template`'s, floor 1.
"""
from __future__ import annotations

from pathlib import Path as _Path
from typing import TYPE_CHECKING, NamedTuple, Optional

from .runfiles import ROLE_TEMPLATE, compose, find_by_role

if TYPE_CHECKING:
    from .persist import Written


def template_filename(label: str) -> str:
    """``<label>.template.toml`` — the NAME, for a caller that has no directory.

    ``describe`` returns ``{filename: text}`` and never touches the filesystem
    itself, so it needs the name rather than a path.  Splitting the rule in two
    would put the naming convention in two places, which is what this pair
    exists to prevent: :func:`template_path` is this joined to a directory.
    """
    return compose(label, ROLE_TEMPLATE)


def template_path(base, label: str) -> "_Path":
    """``<base>/<label>.template.toml`` — **the one place this name is formed.**

    The naming rule is `job-contracts.md` § 6.3's.
    """
    return _Path(base) / template_filename(label)


class TemplateText(str):
    """A CALCULATION'S TEMPLATE TEXT, carrying whose file it is
    (:attr:`label`, `persist.file_label`) to every reader handed it --
    `template.read_template` names its notes by it (`job-contracts.md`
    § 6.1b, *Whose file a note is*)."""
    label: str

    def __new__(cls, text: str, label: str) -> "TemplateText":
        out = super().__new__(cls, text)
        out.label = label
        return out


class TemplateFile(NamedTuple):
    """The calculation's template as read: where it lies, and its text --
    a :class:`TemplateText`, naming it."""
    path: "_Path"
    text: str

    def read(self):
        """This template through its reader (`template.read_template`),
        read by key at any version, its notes naming it
        (`persist.file_label`) -- or the reader's refusal, THE FILE NAMED
        once (`job-contracts.md` § 6.1b)."""
        from .persist import file_label, named_once
        from .template import read_template
        label = file_label(self.path)
        try:
            return read_template(self.text, label=label)
        except ValueError as exc:
            if str(exc).startswith(label):
                raise
            raise type(exc)(named_once(label, exc)) from None


def of(base, label: str) -> Optional[TemplateFile]:
    """THE TEMPLATE'S DOOR (`execution/architecture.md` § 3.2, A16): this
    calculation's template in *base*, read -- the folder's one template,
    named for the calculation's *label* -- or ``None`` when there is none.

    **A folder is one calculation** (`project-layout.md` § 1.4), and its
    template is ``<label>.template.toml`` -- the name :func:`template_path`
    forms for the writers (`molbuilder describe`, the hand-over, the
    Transport tab).  So two templates, or one under another name, is a
    folder molbuilder did not leave, and it is refused by name rather than
    read (W38 M1).  *Nothing here* is ``None``, an answer.

    **A template holds no run setting** (`engines/template.md` § 2;
    `execution/job-request.md` § 2): it is the job request's, so a run
    setting a template written before 2.28.0 holds is said with its value
    and not read, never refused (`template.family`; `job-contracts.md`
    § 6.1b).
    """
    # `.template.toml` IS a role `runfiles.WRITTEN` declares -- the answers
    # file, written once at the bundle root -- so the search is the
    # catalogue's too (`project-layout.md` § 4.5).
    found = find_by_role(base, ROLE_TEMPLATE)
    if not found:
        return None
    if len(found) > 1:
        raise ValueError(
            f"{base} holds {len(found)} templates "
            f"({', '.join(p.name for p in found)}), so which one describes "
            f"this calculation is not answerable from the folder alone. A "
            f"folder is ONE calculation; this one's "
            f"is {template_filename(label)} -- remove the other.")
    if found[0].name != template_filename(label):
        raise ValueError(
            f"{found[0]} is not this calculation's template: a calculation "
            f"labelled {label!r} keeps its parameters in "
            f"{template_filename(label)}, the name it was described with.")
    from .persist import file_label
    text = TemplateText(found[0].read_text(encoding="utf-8"),
                        file_label(found[0]))
    return TemplateFile(found[0], text)


def written_of(base) -> Optional["Written"]:
    """WHAT THE FOLDER'S TEMPLATE STATES OF ITS VERSION AND ITS WRITER
    (`template.written_of`) -- the folder's one template, found by its role
    as :func:`of` finds it, before its description names its label: what a
    description saved with it is dated by where it states no writer
    (`task.family`'s ``dated_by``) -- or ``None`` where the folder holds no
    one template that reads as one."""
    from .persist import file_label
    from .template import written_of as _written_of
    found = find_by_role(base, ROLE_TEMPLATE)
    if len(found) != 1:
        return None
    try:
        text = found[0].read_text(encoding="utf-8")
    except OSError:
        return None
    return _written_of(text, label=file_label(found[0]))


__all__ = ["TemplateFile", "TemplateText", "of", "template_filename",
           "template_path", "written_of"]
