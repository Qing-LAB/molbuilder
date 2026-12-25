"""The bibliography door -- one reader over ``docs/science/references.bib``.

THE ONE HOME for citations (user ruling): every scientific argument
in the validation design starts from a confirmed reference, and this
module is how code reaches it.  Catalogue items name keys
(``Item.refs``); the form resolves them here so the help expander shows
the real title and its DOI -- or, for a web page, its address; ``tests/test_catalogue_refs.py`` pins every
named key to an entry, so an invented citation fails CI instead of
reaching a user.  Engine-manual citations are NOT here -- they ride the
catalogue's ``manual`` key, which names the manual and section directly.

Deliberately a minimal parser: it reads the fields a person needs to
FIND the paper (author, title, journal, volume, pages, year, doi) -- and,
for a source that is a web page, its address: the ``\\url{}`` in its
``howpublished`` (or ``howpublished`` itself, when it is an address alone),
or its ``url`` -- and nothing else.  The .bib file stays the source of truth for BibTeX
consumers; this module never writes it.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional


def bib_path() -> Path:
    """The bib's one location -- beside the science docs it serves.  A11:
    the root comes from its one owner (`molbuilder.repo_root`), never from
    a parent-chain climb; asked when the bib is read, so this module
    imports nothing of molbuilder's and travels beside a job, where
    :func:`cited_keys` is asked of a methods text."""
    from . import repo_root            # inside molbuilder: never asked beside a job
    return repo_root() / "docs" / "science" / "references.bib"


#: HOW A TEXT CITES A KEY: in brackets, one key or a comma list, each
#: backticked or not, a `` §section`` after the last -- never a link's
#: ``[text](url)`` -- or after ``references.bib:``.  A key is a word
#: starting with a letter (``Head1997``, ``vanSetten2018``, ``DLMF``).
_KEY = r"`?[A-Za-z][A-Za-z0-9_]*`?"
_CITED = re.compile(
    r"\[(" + _KEY + r"(?:\s*,\s*" + _KEY + r")*)(?:\s+§[^\]]*)?\](?!\()"
    r"|references\.bib:\s*([A-Za-z][A-Za-z0-9_]*)")


def cited_keys(text: Optional[str]) -> List[str]:
    """THE KEYS ``text`` CITES, in order of first appearance, each once --
    the one reading of the citation syntax (:data:`_CITED`), asked by the
    methods text's bibliography and the References index."""
    seen: Dict[str, None] = {}
    for m in _CITED.finditer(text or ""):
        group = m.group(1) if m.group(1) is not None else m.group(2)
        for key in (k.strip().strip("`") for k in group.split(",")):
            if key:
                seen.setdefault(key, None)
    return list(seen)

_ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", re.M)
_FIELD_RE = re.compile(
    r"^\s*(author|title|journal|booktitle|publisher|volume|pages|year|doi"
    r"|howpublished|url)"
    r"\s*=\s*\{(.*?)\}\s*,?\s*$",
    re.M | re.S)
_URL_MARK = re.compile(r"\\url\{([^}]*)\}")
_ADDRESS = re.compile(r"https?://\S+")


def _address(raw: str) -> str:
    """A web page's address in a ``howpublished`` or ``url`` field: its
    ``\\url{}``, or the field itself when it is an address alone; ``""``
    when the field names no address (a conference abstract)."""
    mark = _URL_MARK.search(raw)
    if mark:
        return mark.group(1).strip()
    raw = raw.strip()
    return raw if _ADDRESS.fullmatch(raw) else ""


#: A TeX accent's command and the combining mark it puts on its letter.
_ACCENTS = {'"': "\u0308", "'": "\u0301", "`": "\u0300", "^": "\u0302",
            "~": "\u0303", "=": "\u0304", ".": "\u0307", "r": "\u030a",
            "v": "\u030c", "u": "\u0306", "H": "\u030b", "c": "\u0327",
            "k": "\u0328"}
#: A TeX letter or sign written as a command, and the character it is.
_LETTERS = {"l": "ł", "L": "Ł", "o": "ø", "O": "Ø", "ss": "ß", "ae": "æ",
            "AE": "Æ", "aa": "å", "AA": "Å", "oe": "œ", "OE": "Œ", "i": "ı",
            "S": "§", "P": "¶", "&": "&", "_": "_", "%": "%", "$": "$",
            "#": "#"}
_SUBSCRIPT_DIGITS = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
_SUPERSCRIPT_DIGITS = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")


def _typeset_math(m: "re.Match") -> str:
    """A ``$…$`` as typeset text: a subscript or superscript of digits as
    one (``$_{20}$`` ₂₀), anything else as its letters (``$k$`` k)."""
    body = re.sub(
        r"_\{?([0-9+\-=()]+)\}?",
        lambda s: s.group(1).translate(_SUBSCRIPT_DIGITS), m.group(1))
    return re.sub(
        r"\^\{?([0-9+\-=()]+)\}?",
        lambda s: s.group(1).translate(_SUPERSCRIPT_DIGITS), body)


def _clean(v: str) -> str:
    """A field as a person reads it -- the bibliography's TeX marks shown as
    the typeset text they stand for (`engines/template.md` § 5, `refs`; the
    person, 2026-12-24): an accent on its letter (``{\\"o}`` ö), a letter
    written as a command (``{\\l}`` ł, ``\\S`` §), ``--`` and ``---`` as
    – and —, ````` `` '' ````` as “ ”, a math subscript as one, a tie as a
    space; braces and runs of white space gone.  Standard library alone:
    this module travels beside a job."""
    v = re.sub(r"\\([\"'`^~=.])\s*\{?([A-Za-z])\}?",
               lambda m: m.group(2) + _ACCENTS[m.group(1)], v)
    v = re.sub(r"\\([ruvHck])(?:\{([A-Za-z])\}|\s+([A-Za-z]))",
               lambda m: (m.group(2) or m.group(3)) + _ACCENTS[m.group(1)], v)
    v = re.sub(r"\\(ss|ae|AE|aa|AA|oe|OE|[lLoOiSP])(?![A-Za-z])\s?",
               lambda m: _LETTERS[m.group(1)], v)
    v = re.sub(r"(?<!\\)\$([^$]*)\$", _typeset_math, v)
    v = re.sub(r"\\([&_%$#])", lambda m: _LETTERS[m.group(1)], v)
    v = v.replace("---", "—").replace("--", "–")
    v = v.replace("``", "“").replace("''", "”").replace("~", " ")
    v = re.sub(r"\s+", " ", v).strip()
    return unicodedata.normalize("NFC", v.replace("{", "").replace("}", ""))


@lru_cache(maxsize=1)
def _entries() -> Dict[str, Dict[str, str]]:
    text = bib_path().read_text(encoding="utf-8")
    out: Dict[str, Dict[str, str]] = {}
    marks = list(_ENTRY_RE.finditer(text))
    for i, m in enumerate(marks):
        body = text[m.end(): marks[i + 1].start() if i + 1 < len(marks)
                    else len(text)]
        fields: Dict[str, str] = {}
        for k, v in _FIELD_RE.findall(body):
            if k in ("howpublished", "url"):
                if _address(v):
                    fields.setdefault("url", _address(v))
            else:
                fields[k] = _clean(v)
        out[m.group(2)] = fields
    return out


def known_keys() -> frozenset:
    """Every key the bib defines -- what the CI pin checks against."""
    return frozenset(_entries())


def citation_for(key: str) -> Optional[Dict[str, str]]:
    """The fields a person needs to find the paper -- its DOI, or a web
    page's address (``url``, ``""`` for neither) -- or ``None`` for an
    unknown key (the caller decides whether that is an error; the form
    simply omits, because the TEST is where an unknown key must fail)."""
    e = _entries().get(key)
    if e is None:
        return None
    parts = []
    if e.get("author"):
        first = e["author"].split(" and ")[0]
        parts.append(first + (" et al." if " and " in e["author"] else ""))
    for f in ("journal", "booktitle", "publisher"):
        if e.get(f):
            parts.append(e[f])
            break
    if e.get("volume"):
        parts.append("vol. " + e["volume"])
    if e.get("year"):
        parts.append("(" + e["year"] + ")")
    return {
        "key":   key,
        "title": e.get("title", ""),
        "text":  ", ".join(parts),
        "doi":   e.get("doi", ""),
        "url":   e.get("url", ""),
    }


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle: nothing -- it
#: imports the standard library alone (`runwrap.bundle_members`).
TRAVELS_WITH: tuple = ()

