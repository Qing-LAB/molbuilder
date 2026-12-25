"""What a cited run contributes to a transport description — the DEFAULTS.

Contract: [`engines/transport.md` § 2a.7](?doc=engines/transport.md), ruling 1
(*"the relaxation DEFAULTS the Class A values; it does not seal them"*), and
[`engines/template.md` § 6.4](?doc=engines/template.md), the `citation` marker.

**One function, called once, at `molbuilder describe`.** It reads what the citation
answers with — its recorded contract (§ 3.1): a cited run's own deck through
`parse.contract.contract_of`, a cited pair's ``info.calculation`` as that door
wrote it when the pair was saved — and returns the
:class:`~molbuilder.config.siesta.SiestaConfig` that `molbuilder describe` writes the
template from. After that the template is the answer and this module has no
further part: `prep` reads the file, not the citation.

**Why this is `describe`'s job and not `prep`'s.** The physics (§ 2a.7) requires the leads and the device to agree
*with each other*, which needs the value to be **single**, not **inherited**.
One template shared by every stage satisfies that exactly, and permits the
ordinary practice of relaxing with a cheap description and transporting with an
accurate one.

**What is taken, and what is not.** The items the catalogue tags
`citation = ["transport"]` — the shared electronic description and how the
cited run's SCF converged — each read from the record by its own name, the
catalogue's. The geometry,
the region partition and the pseudopotentials still travel with the citation
at prep: they are not parameters, they are the structure (§ 2a.3's
*"results that propagate"*, and § 2a.9's structure input).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Tuple
from ..identity import as_typed

if TYPE_CHECKING:                                    # pragma: no cover
    from ..config.siesta import SiestaConfig


def _apply_kgrid(kw: dict, kgrid, shifts=None) -> None:
    """The citation's k-point mesh, as the transport calculation takes it:
    the transverse pair and its offset carry over, and the transport axis is
    laid on by the rule -- one point, no offset -- through the k-point mesh's
    own door (``kmesh.with_fixed``; `engines/siesta.md` § 6.1).

    ONE rule for both kinds and for the person's own mesh.  The cited
    run was a closed periodic calculation and sampled all three axes; a
    transport calculation does not sample the transport axis at all.  Laid on
    here, where the value is born, so the template states what every rung
    writes rather than a component the form would show refused.

    The transmission's grid is NOT written here: left blank, it is three
    times this pair in the electrode plane, worked out when its deck is
    written (`kmesh.mesh_for`; `engines/transport.md` § 0.3b), so it follows
    the shared mesh whenever that changes and is never recorded as the
    citation's or the person's.

    The OFFSET is carried: every rung writes it, and TranSIESTA stops on a
    lead whose offset differs from the device's.  A record that states none
    leaves the item unanswered -- the documented default fills it at prep.
    """
    from ..kmesh import with_fixed
    # A GRID THE RECORD STATES AND THIS CANNOT READ IS REFUSED BY NAME
    # (`engines/transport-tab.md` § 5: a stated value is never dropped in
    # silence -- it was, until 2026-10-18, and the panel read *not chosen*).
    try:
        counts = tuple(int(v) for v in kgrid)
    except (TypeError, ValueError):
        raise ValueError(
            f"the cited record states a k-point grid this build cannot "
            f"read: {kgrid!r} (three whole numbers expected)")
    if len(counts) != 3:
        raise ValueError(
            f"the cited record states a k-point grid of {len(counts)} "
            f"entries, not three: {kgrid!r}")
    kw["kgrid"] = with_fixed("kgrid", counts, "transport")
    try:
        offset = tuple(float(v) for v in shifts) if shifts else None
    except (TypeError, ValueError):
        offset = None
    if offset is not None and len(offset) == 3:
        kw["kgrid_displacement"] = with_fixed("kgrid_displacement", offset,
                                              "transport")


@dataclass(frozen=True)
class CitationAnswers:
    """What the citation answers of the items it defaults
    (`engines/transport.md` § 3.1, `engines/transport-tab.md` § 2): ``values``
    in ``SiestaConfig``'s field names; ``kind`` the citation's (its class's
    word, ``"run"`` or ``"pair"``); ``stated`` whether its record states a
    contract at all -- a record that states nothing, or a deck the unit door
    could not read, answers no value; ``asks`` the items it asks of the person
    (:func:`asked_of_the_person`); and ``source_name`` the file the answers
    were read from."""
    values: Dict[str, Any]
    kind: str
    stated: bool
    asks: Tuple[str, ...] = ()
    source_name: str = ""
    #: The charge the cited run carried -- 0 when it answers none.  Not a
    #: value of the transport template (the junction is neutral by rule);
    #: read so a charged citation is said by name (ES7,
    #: :func:`charge_finding`).
    net_charge: int = 0


def citation_answers(cited) -> CitationAnswers:
    """Read the citation once (`engines/transport-tab.md` § 1: at `molbuilder
    describe`, into this calculation's own template) -- ``cited`` as the
    citation's door classified it (`compose.resolve_citation`): its recorded
    contract -- a cited run's, its view as the Results tab reads it
    (`runs.view_of`: its deck through `contract_of`), a cited pair's
    ``info.calculation`` as that door wrote it -- each item the catalogue tags
    ``citation = ["transport"]`` taken by its own name, the k-point mesh by its
    rule (:func:`_apply_kgrid`)."""
    from .compose import CitedPair
    from ..parse.contract import K_MESH_RECORD_KEYS
    from ..runs import declared, view_of
    from .. import template as _T

    if isinstance(cited, CitedPair):
        record, name = cited.calculation, cited.path.name
    else:
        deck = declared(cited.run).deck
        record = (view_of(cited.run).info or {}).get("calculation")
        name = deck.name if deck is not None else ""
    contract = (record or {}).get("contract") or {}
    said = {"kind": cited.kind, "asks": asked_of_the_person(cited.kind),
            "source_name": name}
    if not contract:
        # A record that states nothing -- a deck the unit door refuses
        # answers nothing here; the refusal itself is prep's to raise, by
        # name.
        return CitationAnswers(values={}, stated=False, **said)
    taken = [it.name for it in _T.select(_T.catalogue(), engine="siesta",
                                         citation="transport")
             if it.name not in K_MESH_RECORD_KEYS]
    kw: Dict[str, Any] = {k: contract[k] for k in taken
                          if contract.get(k) is not None}
    if contract.get("kgrid"):
        _apply_kgrid(kw, contract["kgrid"],       # the one rule, both kinds
                     contract.get("kgrid_displacement"))
    charge = int(contract.get("net_charge") or 0)
    # A FIXED COUNT A TRANSPORT RUNG CANNOT HOLD is not defaulted
    # (`engines/transport.md` § 3.1's spin note, T-F20): TranSIESTA stops on
    # a fixed total spin, so under `unrestricted` the cited run's number is
    # not a value this calculation can take -- the count is left blank and
    # floats by the kind's own rule (`electronic_state.count_must_float`),
    # which each rung's deck says.
    from ..electronic_state import FREE, count_must_float
    # ...NOR A TREATMENT THE KIND DOES NOT OFFER -- the treatment and its
    # count are left blank and worked out on the junction, which each rung's
    # deck says (`template.md` § 6.3a).
    _can = _T.offered(_T.one(_T.catalogue(), "spin_treatment",
                             engine="siesta"), "siesta", "transport")
    if (kw.get("spin_treatment") is not None
            and not _T.is_member(kw["spin_treatment"], _can)):
        kw.pop("spin_treatment")
        kw.pop("unpaired_electrons", None)
    if (count_must_float("siesta", "transport", kw.get("spin_treatment"))
            and kw.get("unpaired_electrons") not in (None, FREE)):
        kw.pop("unpaired_electrons")
    if "mesh_cutoff" in kw:
        kw["mesh_cutoff"] = float(kw["mesh_cutoff"])
    return CitationAnswers(values=kw, stated=True, net_charge=charge,
                           **said)


def charge_finding(answers: CitationAnswers):
    """ES7 (`science/chemistry-correctness.md` § 2a): the charge a transport
    calculation carries is its kind's (the kind table's `charge`, the
    record the state's rule and the settings gate read); a geometry relaxed
    at another is said in the record's own reason -- a warning, never a
    stop (the user, 2026-11-18) -- or ``None`` where the charges agree."""
    from ..issues import Issue
    from ..kind_table import kind as _kind
    kind = _kind("transport")
    fixed = kind.charge
    if answers.net_charge == fixed.value:
        return None
    return Issue(
        "warn",
        f"the cited relaxation was run at a charge of "
        f"{answers.net_charge:+d} ({answers.source_name or 'its record'}), "
        f"and {kind.with_article} is computed at {fixed.value:+d} -- "
        f"{fixed.why}.  So the junction is computed at {fixed.value:+d} on "
        f"a geometry relaxed at {answers.net_charge:+d}.  For the geometry "
        f"of the junction at {fixed.value:+d}, relax it at that charge and "
        f"cite that relaxation.",
        where="config.net_charge")


def siesta_config_from_citation(answers: CitationAnswers, *, label: str,
                                blank=(), **chosen
                                ) -> "Tuple[SiestaConfig, Dict[str, str]]":
    """``(config, sources)``: the config `molbuilder describe` and the
    describe door write a transport template from, and who set each value
    -- the citation's ``answers`` (:func:`citation_answers`), then what the
    person chose on the shared panel (``chosen``, in the same field names)
    laid over them -- the person may change any of it, for every rung that
    reads it at once (`engines/transport.md` § 2a.7 ruling 1).

    ``blank`` names the items the person emptied on the panel: a blank is
    not chosen (`web/form-schema.md` § 1.1), so the citation's value is not
    applied to them -- for the electronic state that blank is the answer
    "work it out" (`science/chemistry-correctness.md` § 2a).
    """
    from ..config.siesta import SiestaConfig
    # UNDER BOTH, the one default (`engines/template.md` § 5.4, § 6.3a),
    # and WHO SET EACH (§ 6.6 obligation 2), by the one door every
    # road asks: the citation's answers -- its recorded contract -- then
    # what the person chose on the shared panel over them, and the
    # calculation's own name.  A value the panel holds as the citation
    # answered it is the citation's: the panel is drawn holding those
    # answers and sends what it holds.  Every other item is nobody's choice.
    from ..template import stated_config
    cited = {k: v for k, v in answers.values.items() if k not in blank}
    mine = {k: v for k, v in _the_persons(chosen).items()
            if not (k in cited and cited[k] == v)}
    return stated_config(SiestaConfig, "transport", (cited, "cited"),
                         ({**mine, "system_label": label}, "person"))


def asked_of_the_person(kind: str) -> Tuple[str, ...]:
    """THE `setup` ITEMS A CITATION ASKS OF THE PERSON, by its ``kind`` --
    its class's word (`compose.CitedRun.kind`, `CitedPair.kind`), or the
    composed record's provenance, which is written from it
    (`engines/transport.md` § 3.1, `engines/transport-tab.md` § 2): a cited
    pair brings no pseudopotentials, so its directory -- ``psml_lib`` -- is
    asked; a cited run's travel with it, so nothing is.  Asked by the
    pseudopotential check, the shared panel, prep's source of the
    pseudopotentials, the seed deck's note and describe's answer alike, so the
    field shows exactly when the check requires it and the files come from
    where every surface says."""
    from .compose import CitedPair
    return ("psml_lib",) if kind == CitedPair.kind else ()


def check_pseudopotentials(cited, psml_lib) -> None:
    """THE PSEUDOPOTENTIALS BY THE CITATION'S KIND (`engines/transport.md`
    § 3.1), asked by the kind's one describe (`transport.describe`), which
    `molbuilder describe` and the Transport tab's Describe both take: a cited run's
    travel with it, so a directory named for one is refused; a cited pair
    brings none, so the directory that holds them all is required, as a
    structure optimization's is (:func:`asked_of_the_person`).  Raises
    ``ValueError`` naming the rule."""
    asked = "psml_lib" in asked_of_the_person(cited.kind)
    if asked and not psml_lib:
        raise ValueError(
            f"{cited.path.name} is a structure pair, and a pair brings no "
            f"pseudopotentials: name the directory that holds them all "
            f"(`{as_typed('describe', '--psml-lib', 'DIR')}`, the template's `psml_lib`), as a "
            f"structure optimization does -- the convention is the bare name "
            f"`pseudopotential`, the projects tree's own"
            f".")
    if not asked and psml_lib:
        raise ValueError(
            "a pseudopotential directory does not apply to a cited run -- its "
            "pseudopotentials travel with it.")


def _the_persons(chosen) -> Dict[str, Any]:
    """What the person chose on the shared panel, a k-point mesh they set
    laid out by the one k-mesh rule (:func:`_apply_kgrid`)."""
    mine = {k: v for k, v in chosen.items() if v is not None}
    if mine.get("kgrid") is not None:
        _apply_kgrid(mine, mine["kgrid"])
    return mine


def transport_template_text(answers: CitationAnswers, *, label: str,
                            blank=(), **chosen) -> str:
    """The text of a transport description's template, from the citation's
    ``answers`` (:func:`citation_answers`) -- **the one door it is written
    through**, by the kind's one describe (`transport.describe`) and drawn
    by the Transport tab's schema route, so the file cannot differ by the
    road that made it, nor the tab show another.

    Its values are :func:`siesta_config_from_citation`'s: the citation's
    answers with the person's choices laid over them.  **A `citation` row
    neither the citation nor the person answered is written VALUELESS**
    (`engines/transport-tab.md` § 5; `template.md` § 6.6 obligation 2): a deck
    the unit door could not read answers no basis, and a value written there
    would claim a run said something no run said -- after which no surface can
    tell the person's 300 Ry from nobody's.  What `prep` then writes into the
    deck for such a row is the documented default, marked as nobody's choice
    (§ 6.6 obligation 4) -- that is `prep`'s to do, not this file's to
    pre-empt.

    ``blank`` (:func:`siesta_config_from_citation`) is written valueless
    too: a row the person emptied on the shared panel is not chosen -- a
    spin among them the junction's to work out at prep, as the chemistry
    card beside it says.
    """
    from .. import template as _T
    # THE CITATION READ ONCE (`engines/transport-tab.md` § 1), by the caller
    # (:func:`citation_answers`), every frame of a frame set and the electrode
    # gate with it.
    cited = answers
    cfg, sources = siesta_config_from_citation(cited, label=label,
                                               blank=blank, **chosen)
    unanswered = sorted(
        it.name for it in _T.select(_T.catalogue(), engine="siesta",
                                    citation="transport")
        if it.name not in sources)
    # A CITED RUN'S PSEUDOPOTENTIALS TRAVEL WITH IT (`asked_of_the_person`):
    # the citation answers the directory, whatever else its record states,
    # so no surface says it is nobody's.
    if "psml_lib" not in cited.asks:
        sources["psml_lib"] = "cited"
    return _T.template_with_values(cfg, engine="siesta",
                                   calculation="transport",
                                   valueless=unanswered, sources=sources)
