# Transport chapter — the template debate, the road as designed, and the pieces-table essay

*Archived 2026-12-24 from `engines/transport.md`, when the chapter was split
by subject. History, not rules. The rules these passages led to stand in the
chapter: transport's rows are in the one catalogue, tagged
`calculations = ["transport"]` (`engines/transport.md` § 3.3,
`engines/template.md` § 6.3), and what a transport template holds is § 3.4;
the road as it runs is § 3.5, every step of it a function that exists; the
pieces table names roles (§ 6). What follows is the text as it stood at
release 2.116.3; its section numbers are the chapter's then.*

---

## 1. The former § 3.3 — Transport is a calculation KIND, measured, not asserted

The 2026-08/09 question whether transport gets a template of its own, and the
measurement that settled it (its table's vibration column as corrected on
2026-12-24 against the catalogue).

The question this section answers is the one that decides everything below it:
**does transport share enough with the calculations that already work to be
carried by the same template, or is it different enough to need its own?**

The framework's own protocol names transport by name
([`template.md`](?doc=engines/template.md) § 6.3, user ruling 2026-08-21):

> *"a new calculation kind means **new rows in this one catalogue, never a
> second template file**, as transport's are. The kind declares its own rows
> with `calculations = [...]` … A second catalogue per kind would be § 2.1a's
> two-homes drift all over again, one axis over."*

And the design of record agrees, in its own ruling body
([`archive/2026-09-01-transport-design.md`](?doc=archive/2026-09-01-transport-design.md) § 2):

> *"What stays identical to every other task — deliberately: the portable-folder
> rule, the verbs, attempts, **the template/catalogue machinery for transport's
> own parameters**, and the sweep axis. **Only the input model is new: one slot,
> filled by an explicit citation.**"*

§ 4.2 of that document even calls the transmission knobs *"transport-template
fields"*. **There is no ruling anywhere that transport has no template.**

### What the measurement says

The vibration kind is the worked precedent: *"its template is the rows every
kind carries, the rows it shares with an optimization (the relaxation
settings, `restart`, `net_charge`), and its own declared rows"*
([`template.md`](?doc=engines/template.md) § 6.3). Measured against the live
catalogue:

| | vibration | transport |
|---|---|---|
| catalogue rows of its own | 25 tagged `calculations = ["vibration"]` alone (9 SIESTA, 9 PySCF, 7 both), beside the 6 it shares with an optimization | its NEGF and TBtrans rows, `calculations = ["transport"]` |
| base it inherits | the items an optimization carries on its engine (SIESTA or PySCF) | **the SIESTA rows every SIESTA calculation shares** |
| of that base, what it must EXCLUDE | the rows tagged for other kinds only — `write_md_*`, `optimize` and transport's | **the rows tagged for other kinds** — the relaxation driver (`relax_*`, `write_md_*`), `restart`, and the vibration and optical rows |
| deck shapes | 3 on SIESTA (its relax, force-constant and optical parts), 1 script on PySCF | **4** |
| binaries | 1 per engine | **2** (`siesta`, then `tbtrans` on stage 5) |

**The overlap is large, and that is the finding.** Every transport stage *is* a
SIESTA run — the seed is a plain SCF, each electrode is an SCF, the device is an
SCF with open boundaries — so all four need `DM.Tolerance`, `MaxSCFIterations`,
`MeshCutoff`, `PAO.BasisSize`, `XC.*`. Transport is **the siesta base minus the
relaxation driver plus the NEGF/TBtrans surface**: structurally the same
relationship vibration has to optimization, with a subtraction as well as an
addition.

**Decision: rows in the one catalogue, tagged `calculations = ["transport"]`.**
No second catalogue ([`template.md`](?doc=engines/template.md) § 6.3 forbids it) and no second authored file (the
measurement gives no cause). The per-calculation `<label>.template.toml` every
calculation already gets is where transport's narrowed set lands.

---

## 2. The former § 3.5 — the road, as designed

§ 3.5 named the road the design had drawn and marked the one step that was
new. The road itself stays in the chapter; these were its design-time words:

> One direction, and every step is a function that already exists except where
> marked **[new]**.
>
> ```
>         ├─ spec_for(struct, config, names=…, calculation="transport")  [new arm]
> ```
>
> The only genuinely transport-specific code in that chain is the **input model** —
> `compose_junction` and the citation fill — which is exactly what the design of
> record said would be new, and nothing else.

---

## 3. The former § 6a — why the pieces table names roles and not functions

A documentation rule and a measured lint run, written inside the transport
chapter; the § 6 it speaks of is the chapter's pieces table.

A map for a reader stays true longer when it names where a role lives than
which functions implement it: an enumeration must be hand-swept on every
deletion; a rule need not be.

**So the rule this section adds:** a contract enumerates only where **the list
itself is the guarantee**. § 5's invariants are a list because the SET
is what is promised — drop one and the promise changes. The catalogue's rows are
a list because a missing row is a missing keyword. A *pieces* table is not that:
it is a map for a reader, and a map stays true longer when it names **where a
role lives** than when it names **which functions implement it**, because roles
outlive refactors and function lists do not.

**And what to DO about it, which is two things, not a principle.**

**One: reduce the lists.** § 6 above names roles, not function lists — three
fewer things to keep true per module. That is the part that needed no mechanism.

**Two: ask the running product for the lists that must remain, by
MEMBERSHIP.** Some enumerations genuinely are the contract and cannot be
dissolved — the presenters, the routes, the commands. Each is asked of the
product, never of a document: every route of the app's own map has its row in
the path fence's table (`tests/test_the_path_fence.py`), every presenter's
answer a row of `tests/data/presenters.toml` asked of the live page, every
command a group's help names is run (`test_cli`). A document's copy of such a
list is review's (`process/testing.md` § 3a).

> **Membership, never a count — a count hides an even number of errors**: a
> dead row and a missing one cancel; a subset check lets a dead row sit
> forever. A list that is the contract is asserted as equality over the SET.

**What is NOT the answer**, measured so nobody re-proposes it: a general lint
resolving every backticked symbol in every document produced **6,318 candidate
findings** on its first run here, almost all English words in backticks and
frozen archive text. Doc-citation hygiene at that scale is not work. The three
named tables are, because each one is a contract a reader acts on.
