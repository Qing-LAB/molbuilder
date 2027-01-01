# The Transport tab — the parameter surface

**Role:** contract
**Domain:** engines → transport (the Transport tab's page)
**Companions:** [`engines/transport.md`](?doc=engines/transport.md) (the calculation: § 2a the parameter map
and its rulings, § 3.1 what may be cited, § 3.4 the template's shape);
[`web/web-api.md`](?doc=web/web-api.md) § 4 (the tab's routes), § 5d (the describe routes in full);
[`engines/template.md`](?doc=engines/template.md) § 6.4,
§ 6.6 (an item's states and what every surface owes them);
[`web/form-schema.md`](?doc=web/form-schema.md) (the form generated from the
catalogue); [`web/task-setup.md`](?doc=web/task-setup.md) (the run surface
that reads the description); [`engines/siesta.md`](?doc=engines/siesta.md) § 6.1
(the k-point grid writer); [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 11 (a reusing calculation on
this tab).

Part of the transport family; start at [`engines/transport.md`](?doc=engines/transport.md) § 0.

**What this contract owns.** The one statement of the transport parameter
surface, the Transport tab: the three questions it answers (§ 1); choosing
what to cite and what it brought (§ 2); the shared panel and the per-stage
form, two surfaces (§ 3), the form a tab per stage (§ 4); a value nobody
chose (§ 5); checking the decks that will run (§ 6); the marker for a shared
value (§ 7) and the discipline the surface serves (§ 8); one panel per engine
(§ 9); the markers and every door that reads them (§ 10); and the rail, with
the k-point grids as a person meets them (§ 11).

---

## 1. The three questions, answered

| question | the answer, and it is the code's |
|---|---|
| **When do the cited run's values arrive, and may the person change them?** | **Once, at `molbuilder describe`**, into this calculation's own template, by `transport/citation_defaults.py` — *"the whole of the filling"* ([`engines/template.md`](?doc=engines/template.md) § 6.4). After that the template is the answer and `prep` reads the file, never the citation. The person **may change any of them**; a change applies to all five stages at once because there is one template ([`engines/transport.md`](?doc=engines/transport.md) § 2a.7 ruling 1) |
| **Where are the shared values edited?** | In **one panel that writes the template** (§ 3). **Never edited** on the per-stage form, because that form's payload is a stage's override bag and a shared value given to one stage is refused at `prep`. On the transport tab they are **shown by that panel** (§ 3); every other surface that presents the calculation presents them as **read-only echoes naming their source** ([`engines/template.md`](?doc=engines/template.md) § 6.6 obligation 3 — § 10 below says which surface does so today). They are not hidden; they are elsewhere |
| **What generates the form?** | The **catalogue**, narrowed by kind (`catalogue_to_form_schema`), never a dataclass's field list; the markers it reads are § 7's |

---

## 2. Choosing — name the run, and what it brought

The picker takes either kind of [`engines/transport.md`](?doc=engines/transport.md) § 3.1 — a run's folder or a structure pair's
`.xyz` (the shared tree-picker's `any` mode) — and the describe door
classifies each selection before you confirm. A finished optimization's run
of molbuilder's own: the meta line says how it ended and what it converged, then
what its deck answered; a pair: its frames and the deck its record names, then
what that record states:

```
concluded (rc=0 at …) · geometry yes · SZP · 150 Ry · GGA/PBE · k 1x1x1 · 52 atoms
concluded (rc=0 at …) · geometry NO -- its last geometry is the last one SIESTA wrote, not a converged minimum · …
not concluded -- running · last wrote 2m ago
a structure pair · 3 frames · optimized with P/optimization/J/01_coarse/run-0/J_01_coarse.fdf · SZ · 150 Ry · … · 22 atoms
```

A citation the describe door refuses as it classifies it ([`engines/transport.md`](?doc=engines/transport.md)
§ 3.1, *How the citation is read*) is answered *not citable* on the status line, in describe's words, with
its way on (the table there). A path that is neither kind names the whole condition and the road to a
citable run. The citation held stays held. A refusal to compose it is an `error` finding beside the
junction drawn ([`web/tabs.md`](?doc=web/tabs.md) § 4). A relaxation still going is citable here, its line
saying it is still going (the third line above), prep refused until it finishes.

The citation is the tab's one structure door; the sidebar's selection and
commit do not reach it ([`web/tabs.md`](?doc=web/tabs.md) § 1, *Why the tabs
don't hand each other data*).

**A frame set's rows, as it stores them** *(the user, 2026-11-26:
"transport does transport calculation and that's it" — "the frame's own
information is its own, transport does not interpret that at all")*. Under
the meta line stands the frame-set card — one renderer for every page that
shows a citation's frames (`lib/frameset/card.js`: this card, Task setup's
echo — [`web/task-setup.md`](?doc=web/task-setup.md) § 3 — and the Results
tab's report, [`web/results.md`](?doc=web/results.md) § 2.5):

| on the card | what it shows | whose words |
|---|---|---|
| *N frames* | how many frames the set holds | the set's |
| the structure's rows | a table of each row's stored name, its value and its unit, in the order the set writes them — *vibration_run P/spectrum/V/01_freq/run-0 · vibration_result_sha256 3f9a… · mass_source standard atomic weights · assumptions … · sampling_rule gauss-hermite · sampling_nodes 3 · quantum 1 · mode_index_1based 6 · frequency_cm1 2548.37 · …* for a mode's set a vibration wrote, each a row of the table; whatever rows a person's set states. A whole number is shown whole, never rounded to its leading figures; the dimensionless `1` gets no unit | the set's, as stored |
| the frames | a table, a row per frame, numbered as the frame bar numbers them (1 … F), each frame's rows a column under its stored name and unit (*displacement_ang*, *weight*) | the set's, as stored |
| under the tables, in the warning tone every surface gives a warning ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 5) | what is said of the weights — a frame stating none, a sum off 1 (`frameset.FrameRows.warnings`) — and, for a calculation's citation, a cited pair no longer as its record pinned it: *the cited pair has changed since this calculation cited it — set.xyz is not as its record pinned: the frames shown are the ones the calculation ran; cite the pair as it is now in a new calculation, or put it back* (`compose.pair_changed_said`, the comparison `workingcopy_structure.pair_files_changed`, which the composition refuses on, [`engines/transport.md`](?doc=engines/transport.md) § 3.1) | transport's own |

**Transport reads only each frame's weight**
([`engines/transport-results.md`](?doc=engines/transport-results.md) § 5)
**and interprets none of the other rows**: no row is put in other words,
given a meaning, read for what the set is, how its frames were made or where
they came from — those are the set's own, said by its maker where it is made
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5.1,
each row's `note` in the file); its rows' notes are not drawn. The rows drawn
are **of the frames the page draws** — the composed junction on the Results
tab and in the reuse answer, the citation as read at the describe door, and
at Task setup the frames the calculation composed once its first prep has
(`compose.cited_frames` given its folder), the pair read now before it — so
a pair moved or deleted after the calculation ran takes nothing from its
card. For frames stating no rows — a calculation composed before 2.86.0,
whose frames a citation now refuses
([`engines/transport.md`](?doc=engines/transport.md) § 3.1) — *N frames*
alone, and what is said of the pair beneath, the report's average saying why
it has none; for one structure, nothing.

**Where the card's data comes from**: each answer's `frame_set` —
`{n_frames, definition, said}`, the definition transport's
`frame_average.answer`, the rows as stored, and `said` the citation's words
(the blueprints' one helper, `_shared.cited_pair_said`, given the record's
`files` mapping). Three doors serve it: the transport blueprint's describe
door; its `/api/transport/record`, whose `frame_set` is the composed
junction's frames, the pair's files checked against the record's sha256 (the
Results tab's frame-set card, [`web/results.md`](?doc=web/results.md) § 2.5);
and the build blueprint's folder answer for Task setup
(`/api/task-setup/folder`). `summarize`, which is transport's, prints the
rows as stored beneath the average — name, value, unit as written, none for
the dimensionless `1` — a whole number whole.

**The pseudopotential directory is asked for a pair**, on the shared panel:
the `setup` items a citation asks of the person
(`citation_defaults.asked_of_the_person` — `psml_lib` for a pair, which
brings none; nothing for a run, whose pseudopotentials travel with it) join
the panel, and the describe door's check (`check_pseudopotentials`) asks the
same function — so the field shows exactly when the check requires it.

## 3. The surface is TWO surfaces, and that is the whole design

A person meets two panels and they are not the same kind of thing:

| | **the shared panel** | **the per-stage form** |
|---|---|---|
| what it edits | the **template** | a stage's **override bag** |
| what belongs on it | every value binding all five stages — Class A ([`engines/transport.md`](?doc=engines/transport.md) § 2a.3) | Class C, the values a stage owns alone |
| how many | **one**, for the calculation | one per stage — a tab each, on one card (§ 4) |
| the warning it carries | *changing this rebuilds every stage that reads it* | none needed |
| what it must never offer as a control | a stage-local value | **a shared value** — offering one is a control `prep` refuses. On this tab the shared panel, card 2, above it (card 4) is where every shared value is shown, so the form carries no second copy (§ 10) |

One editing surface, many read-only echoes ([`engines/transport.md`](?doc=engines/transport.md) § 2a.6): one form for both would
either hide the shared values with nowhere to put them, or offer them and be
refused at prep.

**Both surfaces are generated from the catalogue**, narrowed by kind, by the
same call the Structure optimization tab makes. Which fields land on which is answered by the
markers the catalogue carries, never by a list a blueprint keeps:

| marker | means | shared panel | per-stage form |
|---|---|---|---|
| `calculations` | not a parameter of this kind | — | — |
| `allocation` | the run states it, on its run card or a prep flag — never the template ([`engines/template.md`](?doc=engines/template.md) § 6.4) | no | no |
| `role` | the stage's own identity; a choice with one correct answer | no | never a control: **echoed read-only** at the stage's answer, with why (`locked`, [`web/form-schema.md`](?doc=web/form-schema.md) § 1.1; 2026-09-30) |
| `shared` *(§ 7, decided 2026-09-24)* | binds every stage | **yes** — except the `setup` group, whose two members the description (the identity) and the citation (the pseudopotentials: a cited run's travel with it) answer themselves, save what the citation asks of the person — a pair's pseudopotential directory (§ 2, `citation_defaults.asked_of_the_person`); the same group rule that keeps `staging` off every form ([`web/form-schema.md`](?doc=web/form-schema.md) § 1.3) | **no** |
| `citation` | a cited run DEFAULTS it at `molbuilder describe` | yes for a shared row, its provenance shown | for a stage's own row — the SCF stages' mixer and criteria ([`engines/transport.md`](?doc=engines/transport.md) § 3.1) — the template's value from the citation, as a blank field's hint |
| `stages` | only these stages may own it | — | offered on those stages' tabs alone |

**`citation` is not the same as `shared`.** `citation` says *who supplies the
default*; `shared` says *who it binds*. The electronic contract's `citation`
rows are shared; the SCF stages' mixer and criteria are `citation` rows each
stage holds its own copy of ([`engines/transport.md`](?doc=engines/transport.md) § 3.1). Class A also holds rows nobody's run
answers: `species_order`, `electrodes_bulk`, the pseudopotentials and the
label.
Both surfaces are served by `/api/transport/schema?surface=rung|shared`
from `catalogue_to_form_schema(surface=)`, and given the citation **both are
drawn from the template this tab's describe will write** — the one text the
describe writes (`citation_defaults.transport_template_text`, the panel's
values typed by `transport.describe.shared_of`), so the tab cannot show one
calculation and describe another. Each field
carries the template's value and its source ([`web/form-schema.md`](?doc=web/form-schema.md) § 1.1): the
shared panel **holds** them, the citation's answers named as such; a stage's
tab holds the stage's own values, and shows the template's as what a blank
field runs. A stage's tab is drawn from what the shared panel holds too, and
again whenever it changes. The transmission k-point grid is left blank by
Describe, and a blank one is three times the shared grid, worked out when the
transmission's deck is written (`kmesh.mesh_for`, [`engines/transport.md`](?doc=engines/transport.md) § 0.3b) — so it follows the
shared grid, cited or set, whenever that changes.

The organisation of each panel is [`web/form-schema.md`](?doc=web/form-schema.md) § 1.3's two axes and
is not chosen here: `group` is the outer card, `category` the legend inside.

## 4. The per-stage form is a TAB PER STAGE, and its cards fold *(user, 2026-09-24)*

**A stage tab's control ids carry the stage** (`t-<rung>-<item>`; the schema
route's `id_prefix`), so no two tabs share an id and a finding's `where` lands
on one control ([`science/validation.md`](?doc=science/validation.md) § 4.1
R2) *(2026-10-08)*.

*(User: "use foldable cards, tabs etc to logically separate and organize the
items"; "use clear titles and notes and index numbers to let the user see the
flow and logical between those sections to understand how to setup in the
correct order".)*

| | why |
|---|---|
| **One tab per stage**, in ladder order, numbered `1 · seed` … `5 · transmission`. The strip is `lib/tab-strip.js`'s, the switcher the engine strips already use | the person answers *which stage* by choosing the tab. A value typed there is that stage's own override bag; nothing routes |
| **Each tab opens with one line** on what the stage computes and what it hands on — `transport/stages.py::rung_notes()`, its numbers read from the catalogue and `kmesh`, served by the schema route | the flow [`engines/transport.md`](?doc=engines/transport.md) § 6.1 draws, read at the point of setting |
| **A tab offers** the items the stage owns (`stages` names it) and the items any stage may set (no `stages`) | never another stage's item — that is on its own tab — and never a shared one — that is card 2 |
| **Inside a tab the group cards fold** (`renderForm`'s `foldable` option, [`web/form-schema.md`](?doc=web/form-schema.md) § 1.3): a card holding an item the stage OWNS opens; a card holding only any-stage items starts folded, its summary naming the count. **Every card is named with the stage** (*seed · Convergence targets*) and one sentence above them says the values are the stage's own over the template's — the schema's `card_prefix` and `stage_words` *(user, 2026-10-09: "make sure the title and text in each panel for these stages are clear ... so the user is not confused by the repetition")* | the stage's own physics is what the eye lands on; the seed, both leads and the device each carry the same SCF settings with their own values, and each tab says whose they are |
| **The describe door takes per-stage bags** — `stages: {rung: {item: value}}`, the shape `task.stages` carries — and refuses a bag naming an item the stage does not own, through the one door `prep` refuses from (`template.why_not_in`, the description's check — `validation/task.py`) | A stage's values are its own bag; nothing routes an item to a stage |
| **The ladder is its five stages, in order** — a transport description's `stages` are `seed`, `electrode_L`, `electrode_R`, `device`, `transmission`, every one — the seed among them, since the device starts from its density (the user, 2026-10-12: the seed is never skipped) — its stages the kind's roles ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3); the description's reader refuses any other ladder, naming the five stages, and Task setup offers no control that would change it ([`web/task-setup.md`](?doc=web/task-setup.md) § 5.3) *(user, 2026-10-11)* | a stage removed, added, renamed or moved is a ladder no prep can walk |
| **Describe is one act, and the server writes it** — `POST /api/transport/describe`, the web spelling of `molbuilder describe --calculation transport`, names the folder (`dest`), refuses where every describe door refuses, and writes the template, `task.json` and `job-request.json`, every file or none; then the description is Task setup's to edit (note ¹) *(user, 2026-10-11)* | The refusal belongs to the door that writes, so the browser writes no file |

¹ **Describe, in full.** The door refuses a folder where
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5 places
no calculation (`describe.refuse_place`), and one that already holds a
description or would put one calculation inside another — the citation's
among them ([`engines/transport.md`](?doc=engines/transport.md) § 3.1)
(`describe.refuse_described`,
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 7,
invariant 2a): every describe door's checks, Build's hand-over's and
`molbuilder describe`'s too. It writes the template, `task.json` and
`job-request.json`, every file or none, through the writer every describe
takes (`describe.write_description`); the browser writes neither
([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 4). Once
written, the description is Task setup's to edit, as every kind's is: each
stage's own values in its Stages card
([`web/task-setup.md`](?doc=web/task-setup.md) § 5.3), the run's settings on
each stage's run card. The citation, the electrode rename and the bias are
what the calculation is (§ 2, [`engines/transport.md`](?doc=engines/transport.md)
§ 4), and Task setup's cards show them and change none. The citation names
the calculation — its run id is derived from it — so a different junction is
a new description in a new folder; the rename and the bias are corrected in
`task.json` itself, in Task setup's editor, as `molbuilder describe`'s
refusal says of a described folder (user, 2026-10-01); a shared value is the
template's, changed in that file.

The numbered cards and the tab strip read as one order: **1 cite the junction
→ 2 the shared description, once → 3 check the chemistry → 4 each stage, on
its tab → 5 describe.**

---

## 5. A value nobody chose is shown as not chosen

[`engines/template.md`](?doc=engines/template.md) § 6.4 already has the state — *no `value`* means *declared,
unresolved; a surface asks for it* — and a valueless item still carries its
`choices`, `range`, `unit` and `help`.

This bites when the cited run's deck cannot be read (a unit this build does
not convert): it then answers none of the shared values, and writing
catalogue defaults into those slots would claim a run said something no run
said — after which no surface could tell the person's 300 Ry from nobody's.

```
400 Ry   from the junction you cited
400 Ry   you set this
(empty)  not chosen — the documented default is written into every deck and marked as nobody's choice
```

**The three states are the file's** *(2026-09-30)*: each template item
records its `source` — `cited` · `person` · `default`
([`engines/template.md`](?doc=engines/template.md) § 6.6) — written by the one door both roads write the
template through, and the panel draws them from it. A value the panel holds
as the citation answered it stays the citation's; a field the person empties
is not chosen, so a `citation` row goes valueless. **On a stage's tab** a
blank field is the stage setting nothing: it runs the template's value, shown
as its hint with whose it is.

**What the third state — not chosen — writes into the deck is not SIESTA's silence.**
[`engines/template.md`](?doc=engines/template.md) § 6.6 obligation 4 *(user, 2026-09-23)*: a value nobody chose is
written as the documented default **and marked as such**, and no value
reaches the engine by omission.

**A citation that answers no settings is the citer's to fill** *(user,
2026-09-24: "when user choose a file that does not contain any reasonable
values, it's user's responsibility to understand that transport calculation
will be useless. contract is clear, workflow is clear")*. The unfilled rows
take the documented default, marked, as above; no surface designs around a
person who leaves the shared panel empty.

---

## 6. Checking — the decks that will actually run

A transport calculation writes several decks: one per stage, and one per bias
point on the two stages that vary over bias. *"What did my settings actually
do"* is not answerable from a form.

| the viewer shows | |
|---|---|
| which decks exist | by stage, and by run and bias point where those levels exist — [`engines/transport.md`](?doc=engines/transport.md) § 2a.11's tree |
| the deck | verbatim, as written |
| its report | the `.validation.txt` written beside it at the same moment |

It **reads and never writes**: a deck is generated by `prep` from the
description, and an editable one would be a second source of truth for what
ran. **It is every calculation's** ([`web/results.md`](?doc=web/results.md) § 2.4):
the Results ladder's *input* and *check report* on each run, frame and
voltage open the file read-only in the sidebar's file viewer — whose *Edit*
is the sidebar's, for any file a person owns, not this view's.

**Where it lives: the Results tab**, the one surface that READS a
calculation (the calculation root's answer carries its stages and the ladder
draws them — [`web/results.md`](?doc=web/results.md) § 2.4). Task setup renders no deck
([`web/task-setup.md`](?doc=web/task-setup.md) § 10), and this tab describes a calculation and does
not read one. The Results sidebar's text presenter already opens a deck and
the `.validation.txt` beside it ([`web/presenters.md`](?doc=web/presenters.md)); what the viewer adds
is the **tree** — which decks exist, by stage, run and bias point, each
with its state.

> **It consumes the calculation-root reader that exists and writes no
> second one.** That reader is the run door's `runs.place_of`, which reads
> the description through `task.of`; the saved history asks
> `calcdirs.described` for its root. A second enumerator of a calculation's
> runs would be the duplication this rule forbids.

---

## 7. A marker for SHARED *(the user, 2026-09-24)*

**The catalogue declares what binds every stage: `shared = ["transport"]`,
beside `citation`** (the user, 2026-09-24: "don't over design"); `citation`
says only who supplies the default. The form, the describe door and `prep`
read that one declaration ([`engines/template.md`](?doc=engines/template.md) § 6.4).
A shared value offered per stage would break the ladder: a `species_order`
override would give the device one orbital ordering and the leads another.

---

## 8. The discipline this surface serves

[`engines/template.md`](?doc=engines/template.md) § 6.6 *(user, 2026-09-23)*: every
parameter is explicit at every step — declared once with its source and its
scope, recorded with its source, shown on every surface and edited in one
place, written into every deck with the value that applies, and traceable
from the deck line back to the decision. For transport that reads: five
stages, five decks, each stating every item of its layout, none relying on a
SIESTA default it did not write; every surface that presents the calculation
presenting every shared value — the shared panel's controls on the transport
tab, read-only echoes naming the source on every other surface ([`engines/template.md`](?doc=engines/template.md) § 6.6
obligation 3); and § 5's three
provenance lines being states of the template file, which records each
value's origin. § 3's row *what it must never offer as a control* means
*never as a control*.

---

## 9. One panel per ENGINE *(user ruling 2026-09-15; restored here 2026-09-24)*

*(User, 2026-09-15: "let's separate transiesta and pySCF engine completely
because the setting etc may be completely different. so why don't we use tab
of different engine to separate them rather than marking each parameters".)*

**The rule: an engine is a PANEL, and a panel's fields are that engine's
alone** — the pattern the Structure-optimization tab already uses: one card,
a sub-tab strip, one panel per engine, one schema answer per engine, and
**one config dataclass per engine**. `SiestaConfig` and `PySCFConfig` share
no field name; that is what actually separates them, and the strip is how a
person sees it.

| | |
|---|---|
| **the card** | the parameters card gains a `.tabs` strip, one `.tab-btn` per KNOWN engine and one `.tab-panel` each — `index.html`'s pattern, reused rather than reinvented |
| **the panel IS the engine** | the active tab is the engine: the Transport tab's script (`lib/transport/core.js`) reads it from the strip and sends it on both schema surfaces (`&engine=`) and in the describe body, and `task.json` records it |
| **the schema** | `/api/transport/schema` answers per engine beside `surface=` (§ 3's two surfaces, each per engine); an unknown engine is a clean refusal, never a defaulted answer. The junction's pick (`describe_attempt`) and Describe name the same engine, the strip's: a junction is composed in its pair's atom order (`kind_table.atom_order`) |
| **one config per engine** | TranSIESTA's is `SiestaConfig` — every stage resolves one, so its panel draws the catalogue's TranSIESTA items; a PySCF-NEGF config is authored WITH that backend, not before — a config nothing renders from is the residue this rule exists to prevent |
| **the override gate follows** | its vocabulary is the SELECTED engine's field names, so a PySCF name is **refused** for a TranSIESTA run rather than accepted and ignored |
| **a known engine with no backend is a DISABLED tab** | *(the user's choice, against hiding it and against live fields)* — drawn from the known engines, disabled, its title saying what would make it live: *no PySCF transport backend is built yet; transport ships on TranSIESTA* — the tab named by the engine's part's own name for the kind where it has a part, else by the engine's. A disabled button cannot be chosen, so nothing can be described on it and no field of its can travel; what it buys is that the separation is visible on the page, and the tab goes live the day a backend registers |
| **what does not change** | the citation, the region labels, the five derived stages, the bias and the shared panel are the **transport calculation's**, not an engine's ([`engines/transport.md`](?doc=engines/transport.md) § 3.1, § 4, § 5). Only the per-stage form is per-engine, because that is the only part of the surface whose vocabulary an engine owns |

The strip is drawn by the page from `kind_table.engine_tabs("transport")` — one tab per engine
molbuilder knows (the engine table), live where the engine runs a
transport calculation (a part of the kind's in the kind table,
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.3), else
disabled with the kind's one sentence (`CalculationKind.why_not_on`) as its title and its panel's one
line. A missing
engine, an unknown one and one with no backend are each refused by name, at
the schema route and at the describe door alike — and `molbuilder describe` refuses
an engine with the same sentence.

---

## 10. The markers, and every door that reads them *(2026-09-24)*

One declaration per question (§ 3, [`engines/template.md`](?doc=engines/template.md) § 6.4), and **a door
that does not read the declaration its question needs is a gap** — this
table is how such a gap is seen. ✅ reads it · ❌ does not · — not this
door's question.

| door | `shared` — binds every stage | `stages` — which stages own it | `role` — the stage decides | `citation` — who defaults it | `allocation` — the scheduler |
|---|---|---|---|---|---|
| the per-stage form (`catalogue_to_form_schema(surface="rung", rung=…)`) | ✅ kept off | ✅ a stage's tab is that stage's bag (§ 4) | ✅ echoed read-only at the stage's answer, never a control | ✅ the template's value, from the citation, as a blank field's hint | ✅ kept off |
| the shared panel (`surface="shared"`) | ✅ is the panel, minus the `setup` group save what the citation asks (§ 2) | — | — | ✅ the citation's answers, each field's source named | ✅ kept off |
| the describe door (`/api/transport/describe`) | ✅ refuses a per-stage override | ✅ refuses a bag naming an item the stage does not own (`template.why_not_in`, the door `prep` asks too) | ✅ refuses | ✅ fills the template through `transport_template_text` | — |
| `molbuilder describe` | — | — | ✅ valueless in the template | ✅ fills, through the same door | ✅ no item — a run setting is the job request's |
| `prep` (`transport.rung.resolve_transport`) | ✅ refuses | ✅ refuses a foreign stage's override *(2026-09-24)* | ✅ refuses a stage override, pin, sweep axis or template value naming one, and puts the stage's answer into its config (`template.role_answers`, *2026-09-29*) | — (reads the template, never the citation) | ✅ fills from the machine |
| Task setup — the column picker (`/api/task-setup/columns`) | ✅ not a column *(2026-09-24)* | ✅ the payload names the owners, and the picker names the calculation's own stages that read each item, on every kind whose stages have roles ([`web/task-setup.md`](?doc=web/task-setup.md) § 5, *2026-10-11*) | ✅ not a column | — | ✅ not a column |
| Task setup — the stage table's cells | — | ✅ a foreign stage's cell is disabled, naming the owners *(2026-09-24)*; on a transport folder the rows are the ladder's five stages, fixed, the seed included (its part in the kind table), and each stage's own values are edited here once the description is written ([`web/task-setup.md`](?doc=web/task-setup.md) § 5.3, *2026-10-11*) | — | — | — |
| Task setup — a read-only echo of every shared value, with its source ([`engines/template.md`](?doc=engines/template.md) § 6.6 obligation 3) | ✅ *Shared by every stage*, on *What came over* *(2026-10-11)* | — | — | ✅ the file records the source, and the hover names it | — |
| Task setup — "What came over": the description's own parameters (the junction it cites, its bias list, its treatment, in the record's one wording of it — the folder answer's `treatment_note` beside `treatment` (`single-bias` / `low-bias-approximation` / `self-consistent`, from `Task.treatment`) — the electrode rename, `swap_electrodes`, said in words, [`engines/transport.md`](?doc=engines/transport.md) § 4; a frame set's card, § 2, from the folder answer's `frame_set`) | — | — | — | ✅ the citation, named | — |
| the deck (`prep` → `prepare_deck`) | ✅ one value, every stage | ✅ each stage its own | ✅ the stage's answer, laid on its config by `resolve` | ✅ who set each value, in its PROVENANCE block — a value nobody chose *not chosen* (obligation 4, 2026-10-11) | ✅ |

---

## 11. The rail, and the k-point grids as a person meets them *(user, 2026-10-09)*

*(User: "include the k-grid details in documents of transport setup/design,
and include in the UI in simple language (no jargon) and clear readability
with examples so that these settings are connected logically as the user walk
through them"; "a side panel in the transport tab (just like the one in the
task setup tab), where some detailed explanation and info can be organized in
a visually logical way".)*

**Beside the five steps, a rail** — the shared two-column page
(`form-components.css` `.page-cols` / `.page-aside`, Task setup's rail) with
four cards about the whole calculation: **the five stages, in order** (the
stage list the schema route answers, each stage's note — the same notes its tab
opens with, `rung_notes()`); **k-points: what each stage samples, and why**; **SCF
settings: each stage has its own**; **after you describe** (prepare, launch,
read back). The rail stays on screen while the steps are worked through.

**The k-point grids, as the page says them** *(revised 2026-10-13; the user:
"the side panel information on the transport calculation in steps should
clarify the correct understanding of k-grid settings in each step"; "organize
in sections rather than in table")* — the physics is [`engines/transport.md`](?doc=engines/transport.md) § 0.2, the order to set
them [`engines/transport.md`](?doc=engines/transport.md) § 0.3, the starting values and the warnings with their literature
[`engines/transport.md`](?doc=engines/transport.md) § 0.3b. The page says it in three places, each from one home, and all three
use the same words: *k-point*, *k-point grid*, *in the electrode plane (x, y)*,
*along z*, and the three settings' names — the shared k-point grid, the leads'
k-points along z, the transmission k-point grid.

* **The side panel's k-points card** (`transport_calculation.html`,
  `#transport-kpoints-card`): first what a k-point is and which directions
  repeat, and the three settings with where each is set; then one short
  section per stage — *Seed*, *Each lead*, *Device*, *Transmission* — each
  saying what that stage samples in the electrode plane and along z, and why;
  then *Setting them up, in order* ([`engines/transport.md`](?doc=engines/transport.md) § 0.3's three steps), the gold example,
  the one-point warning, and the sources. Sections, not a table: the rail is
  narrow (`--page-aside-w`), and a rail card's sections share one small
  heading style (`form-components.css`, `.page-aside .card h3`).
* **Each stage's note** (`transport/stages.py` `rung_notes()`) — the stages card
  lists them, each headed by the stage's own number as its tab is
  (*1 · seed*), and each stage's tab opens with its own — says which
  k-points that stage samples and why, in a sentence or two.
* **Each item's help** (the catalogue, the one home of what it means): the
  why at length, with the manual's words and the engine's lines.

| where you set it | the item, as the form labels it | what it samples | why it is set there |
|---|---|---|---|
| step 2, the shared panel | **k-point grid** (`kgrid`) — the shared k-point grid | in the electrode plane (x, y) — the electrodes are infinite surfaces, so the cell repeats sideways — for the seed, both leads and the device; along z, 1 | the device uses each lead as the bulk of its own electrode region, so the leads and the device must be sampled on the same k-points — TranSIESTA stops otherwise ([`engines/transport.md`](?doc=engines/transport.md) § 0.2). One value, never a single stage's |
| each lead's tab | **Electrode k-points along z** (`electrode_kz`) | along z, for the leads alone | a lead is bulk metal, endless along z, and a short cell along z; its Hamiltonian and Fermi level — what every self-energy is built from and aligned to — need many k-points there (100 by default, warned below 50 and above 200, 0 refused; [`engines/transport.md`](?doc=engines/transport.md) § 0.2, [`engines/transport.md`](?doc=engines/transport.md) § 0.3b). The seed, the device and the transmission take 1 along z |
| the transmission's tab | **Transmission k-point grid (x, y)** (`tbt_k_grid`) | in the electrode plane (x, y), for T(E) alone; along z, 1 | T(E) changes much faster from one k-point to the next than the density does, so it needs more k-points than the SCF stages; left blank it is three times the shared grid and follows it; set, it is the person's, warned if it is coarser than the shared grid ([`engines/transport.md`](?doc=engines/transport.md) § 0.3b); raising it re-runs the transmission alone |

**The example on the page:** a gold junction three gold atoms wide (about
8.7 Å side to side) — a 4 × 4 × 1 shared k-point grid, 100 k-points along z on
each lead, and a 12 × 12 × 1 transmission k-point grid. **One k-point along a
direction the electrodes repeat in** is warned beside the shared panel's or
the transmission's control when the calculation is described ([`engines/transport.md`](?doc=engines/transport.md) § 0.3b).
