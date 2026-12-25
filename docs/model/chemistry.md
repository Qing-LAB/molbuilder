# Chemistry helpers — charge, protonation, hydrogens

**Role:** contract
**Domain:** model
**Companions:** [`model/structure.md`](?doc=model/structure.md) (the `Structure` these operate on),
[`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) + [`science/validation.md`](?doc=science/validation.md) (the
**correctness** half of `chemistry.py` — spin/charge parity, open-shell metals,
ECP resolution, the structure's facts — and the electronic state, which decides
the charge and the spin from them, § 2a),
[`engines/siesta.md`](?doc=engines/siesta.md) + [`engines/pyscf.md`](?doc=engines/pyscf.md) (the emitters that consume the
resolved net charge).

`molbuilder/chemistry.py` (tests: `tests/test_chemistry.py`) analyzes a
`Structure` and cleans it up: it works out the **net charge**, adds missing
**hydrogens**, and relieves atomic **clashes**. All functions are pure (no
global state, no I/O) unless noted.

> **Two halves, two domains.** The module also holds the scientific-correctness
> machinery — spin/charge parity, open-shell-metal detection, PySCF ECP
> resolution, and the `analyze_structure` facts the electronic state decides
> from. That half is a *science* concern (it decides whether a calculation
> setup is physically valid) and lives in `science/` (see the pointer in § 5).
> This doc covers the **structure-chemistry helpers**.

---

## 1. Net charge

Charge is resolved in **one** place so the SIESTA and PySCF emitters don't each
carry their own logic: the charge step of the electronic-state class
([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a),
`electronic_state(struct, cfg, kind=)`, which resolves the charge first and then
the spin at that charge. Both engines' configs carry one field, `net_charge`,
and every deck writer and check reads
`state.net_charge` — the value, where it came from, and why.

```mermaid
flowchart LR
    IN["the charge step<br/>electronic_state(struct, cfg, kind=)"]
    T{"a transport<br/>calculation?"}
    Q{"net_charge<br/>stated?"}
    R{"the structure's run<br/>recorded a charge?"}
    ZERO["0 — rule: the leads<br/>set the electron number"]
    OV["use it as stated<br/>(0 is a statement,<br/>not a blank)"]
    REC["the recorded charge (ES7)"]
    AUTO["formal_charge_from_phosphates(struct)<br/>(count deprotonated phosphate O⁻)"]
    IN --> T
    T -- yes --> ZERO
    T -- no --> Q
    Q -- yes --> OV
    Q -- no --> R
    R -- yes --> REC
    R -- no --> AUTO
```

- **The charge step** — a transport calculation's charge is 0 by rule; otherwise
  a **stated value wins**, `0` included (it is a statement, not a blank); a blank
  takes the charge of the run the structure came out of when it carries that
  record (ES7 — the electronic state travels with the run it starts from,
  [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a.2),
  and only then the phosphate rule below (`phosphate_charges`,
  summed — what `formal_charge_from_phosphates` gives).
- **`formal_charge_from_phosphates(struct)` → int** — the phosphate rule. It
  looks **only at phosphate groups**. For each phosphorus:
  1. Find non-bridging oxygen neighbours (an O whose only heavy neighbour is
     this P). Adjacency is the one bond rule (`bonds_of`, covalent radii
     × 1.2, § 4 — *the user, 2026-12-04: "One rule: radii × 1.2"*), each
     atom read by its element (`is_atom`: a labelled `H1` is a hydrogen); an
     oxygen touching a metal is bonded to it, and so bridging
     (`phosphate_oxygens_on_a_metal`, below).
  2. Count them (`n_nb`) and how many already carry an H (`n_h`). One
     non-bridging O is the implicit `P=O` (contributes **0**); each remaining
     bare O without an H contributes **−1**. So per phosphorus the
     contribution is **`−max(0, n_nb − 1 − n_h)`** — pure arithmetic, no
     atom-name sorting (*which* O is left bare is a protonation choice, § 2).

  `phosphate_charges(struct)` gives each deprotonated phosphate's count
  (`{phosphorus: charge}`), which this sums; the charge's words count them
  as groups — *"3 deprotonated phosphate groups"*, and a group holding more
  than one charge its total, *"1 deprotonated phosphate group, -2 in all"*.
  It does **not** count carboxylates (Asp/Glu), protonated amines (Lys/Arg),
  histidine pKa, sulfonates/sulfates/nitrates, quaternary ammonium nitrogens,
  or a metal ion's own charge — those groups are invisible to it. A user with
  such a system **overrides** via `cfg.net_charge` (both engines); the
  docstring and the emitter specs say so.
- **`phosphate_oxygens_on_a_metal(struct)` → (oxygen, metal) pairs** — the
  phosphate oxygens whose metal lowers this rule's count: a phosphate oxygen
  a metal touches (an element outside `NONMETALS`) is bonded to it, so step 1
  reads it as bridging and step 2 counts no charge for it; named are the
  oxygens bare of hydrogen that the phosphorus alone bonds but for the metal,
  on each phosphorus whose count that lowers — a counter-ion beside a
  deprotonated backbone phosphate the common case. A metal on an ester
  oxygen, on a neutral phosphate's P=O or on its hydroxyl changes no count.
- **`quaternary_ammonium(struct)` → atom indices** — the nitrogens bonded to
  four carbons (the one bond rule, `bonds_of`; each atom by its element,
  `is_atom`): each a +1 whatever the pH — a trimethyl-lysine's NZ, a
  choline's N — which a structure carries as a neutral atom, and a blank
  charge does **not** count.
- **`alkali_and_alkaline_earth_atoms(struct)` → atom indices** — each alkali
  or alkaline-earth metal atom (`ALKALI_AND_ALKALINE_EARTH`, Li–Fr and Be–Ra),
  a counter-ion's charge a blank charge does **not** count.

**The charge's note** (ES9 — one fact, one finding,
[`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a.2;
`validation/chemistry._charge_findings`) — *the user, 2026-12-04: "a simple
note is all we have or a reported number reminder is fine"*. A blank charge
counts the phosphates alone, so when the structure holds a group it does not
count, one note names those atoms, reports the charge the run takes and why,
and asks the person to state it if it differs. A warning only: the
calculation runs as set. Never a computed value — the chemistry is the
engine's. It names:

- **a quaternary ammonium nitrogen, an alkali or alkaline-earth metal atom**,
  in a finite system whose charge was not stated, whatever filled it *(the
  user, 2026-11-18: "Don't count; warn", "Warn on carried too"; 2026-12-04:
  "Warn, don't count")* — *"atom index 7 (Na): alkali or alkaline-earth metal
  -- groups a blank net charge does not count.  The run takes the net charge
  as -1 (detected: 1 deprotonated phosphate group).  State the net charge if
  it differs."*;
- **a phosphate oxygen a metal touches**, where the phosphate rule set the
  charge *("said, never silent")*;
- **with none of these, a peptide whose side chains are charged at pH 7.4** —
  *"peptide side chains charged at pH 7.4 (estimated -1); the run takes the
  net charge as 0 (…), the structure as built.  State the net charge if it
  differs."*

A calculation that repeats the cell (SIESTA's; PySCF computes a cluster)
hears only the phosphate part of the note, and the peptide's note.

Two related counters:
- **`total_electrons(struct, charge=0)` → int** — sum of atomic numbers minus
  the charge (electron count, used by spin-parity checks).
- **`expected_pH7_peptide_charge(struct)` → int | None** — estimates a
  peptide's net charge at physiological pH: **only** Asp/Glu −1, Lys/Arg
  and the methylated lysines (MLZ, MLY, M3L) +1, and the phosphorylated
  residues (SEP, TPO, PTR) −2 — a phosphate monoester whose second proton
  leaves near pH 5.8–6 *(source needed)*.
  His, Cys, Tyr and the free N-/C-termini contribute **0** (His is ambiguous at
  pH 7; the termini cancel for a free peptide). Returns `None` when the
  structure doesn't look like a peptide.

---

## 2. Protonation & hydrogens

- **`protonate_phosphate_oxygens(struct)` → (Structure, n_added)** — adds an H
  to each bare, non-bridging phosphate O that needs one.
  - **Idempotent**: running it twice adds no extra H the second time. If no
    protonation is needed it returns the **same `Structure` instance** (`is`
    identity) with `n_added = 0`.
  - **H geometry**: O–H bond `0.96 Å`; P–O–H angle `109.47°` (sp3
    tetrahedral, computed as `sin = √8 / 3`); the O–H points *outward* from the
    centroid of P's other heavy neighbours, falling back to a perpendicular
    axis when that centroid is collinear with P–O.
  - **Edge cases (must not crash)**: empty structure → `(struct, 0)`; a P with
    a single non-bridging O (a lone `P=O`) → no protonation; mixed protonation
    → the alphabetically-first bare O stays as `P=O`, the rest get H.
- **`add_hydrogens(struct)` → Structure** — a builder's step: general H-addition
  for what a backend returned (correct sp3/sp2/sp geometry), carrying its
  identity columns and title and nothing else ([`model/structure.md`](?doc=model/structure.md) § 2.2a).
  This is what nucleic/3DNA builds route through (see [`engines/builders.md`](?doc=engines/builders.md)).
  - **The backends.** **OpenBabel first** (`OBMol.AddHydrogens()`, no
    ghost-coordinate failure mode), **RDKit fallback**
    (`Chem.AddHs(mol, addCoords=True)`). After either, a pass
    (`_drop_overlapping_hydrogens`) removes any hydrogen that landed within
    0.05 Å of another atom — a real X–H bond is always longer than 0.9 Å (the
    shortest, H–F, about 0.92 Å), so such a hydrogen is a placement artefact.
    RDKit leaves them where the heavy atoms do not fix a hydrogen's place — an exocyclic −NH₂ on a base (adenine N6,
    guanine N2, cytosine N4), a peptide's N-terminal −NH₃⁺ — at the parent
    atom's coordinates, but only on the path that reads a PDB and then adds
    hydrogens (the 3DNA skeleton, `build_peptide`); a molecule built from
    SMILES, the RDKit nucleic backend's included, is unaffected. OpenBabel
    rarely does, writing two hydrogens at one place at a tautomeric or
    ill-defined site. AmberTools' `reduce`, though installed with the AMBER
    backend, is not used: it would mean a subprocess and a temporary file,
    and its edge — protein protonation (histidine tautomers, Asn/Gln flips)
    — is marginal and protein-only, no better than OpenBabel on nucleic
    acids; one in-process placement for peptides and nucleic acids alike
    keeps it uniform.
  - **A ring's bond orders are its chemistry, not its geometry**: OpenBabel
    perceives bond orders from the coordinates, which a heavy-atom skeleton
    does not fix — 3DNA's cytosine has C4–N3 1.34 Å and C4–N4 1.33 Å, and
    every cytosine came out the imino tautomer (an H on N3, measured
    2026-10-31) — so each base's are set from `residues.NUCLEOBASE_BONDS`
    (the canonical amino/keto tautomer, the form in DNA and RNA), and
    tryptophan's indole and histidine's imidazole from
    `residues.AMINO_ACID_RING_BONDS` (OpenBabel cannot kekulize them from
    PeptideBuilder's skeleton: Trp's NE1 no hydrogen, a second on CD1, CE3
    or CZ2; a His the Nδ1 tautomer or, by where it sits, neither ring
    nitrogen protonated and CD2 two — measured 2026-12-04; a neutral
    histidine taken, wherever it sits, with its hydrogen on NE2, the
    tautomer most builders and AMBER take), by `residues.ring_bonds`, before
    the hydrogens are placed — by OpenBabel.
  - **Two residues bond only by their backbone** (a peptide bond's C–N; a
    nucleic acid's O3′–P, its links `backbone_links` answers): a bond
    OpenBabel perceives between them otherwise is two residues too close — a
    mismatched pair at the standard frame, a G's N1 1.17 Å from its A's N1;
    G[TPO]G[PTR]G's phosphate oxygen 1.74 Å from the next phosphotyrosine's
    ring — and is deleted first, each of its atoms given back the hydrogen it
    displaced, else it takes the place of the hydrogens there (`AAAA,TTTG`
    was built three short, G[TPO]GYG four: an odd electron count or a ring a
    hydrogen short; measured 2026-11-18, 2026-12-04). The atoms stay where
    the build put them.
  - **The RDKit fallback**, used only where OpenBabel is absent, reads the
    bases' orders from its own residue templates but drops the hydrogens it
    cannot place (an amino group left one H short), so nucleic acids want
    OpenBabel. Pinned by
    `tests/test_nucleic.py::test_protonation_chemistry_matches_across_backends`.
  - **With neither installed it refuses**: `BackendUnavailable` (defined in
    `chemistry`, `missing="hydrogens"`), naming both installs — a structure
    without its hydrogens gives DFT the wrong electron count, so no
    heavy-atom structure is returned in its place. The Build page answers it
    as advice ([`web/web-api.md`](?doc=web/web-api.md) § 4, the
    `POST /api/build/molecule` row), the CLI as `Error: ...`.

---

## 3. Species labels — the name is the user's, the element is derived

**We do not police names.** A species label is free text the user chose;
`Au1` / `Au2` — two gold species carrying different basis sets or
pseudopotentials — is ordinary input, not a typo. Both engines are built for
it: SIESTA's `%block ChemicalSpeciesLabel` is `index Z label`, and PySCF takes
labelled atoms. What a calculation cannot do without is the **element** behind
the label, and deriving that is ours.

One door does it, and it is **explicit, never clever**:

| Function | Purpose |
|---|---|
| `split_species_label(label)` → `(name, index)` | `"Au1"` → `("Au", 1)`. A run of digits at the END is an index; everything before it is the name. **That is the whole of what a label is read for** |
| `resolve_element(label)` → symbol | splits, then looks the name up **verbatim**. `Au1` → `Au` ✓ · `au` ✗ · `FE` ✗ · `Au_1` ✗ (its name is `Au_`) · `X` ✗ (below). Raises `KeyError` carrying the correction when one exists |
| `atomic_number(label)` → int | `resolve_element`, then one lookup. The Z an engine input needs beside the label |
| `atomic_mass(label)` → float | the standard atomic weight, through the same resolution |
| `symbol_for_z(z)` → symbol | the reverse, for a file that stores atomic numbers (SIESTA's `.XV`, its `MD.nc`): ASE's table (`ase.data.chemical_symbols`), the one `atomic_number` reads, so every element it names reads back; a number no element holds is refused — never a placeholder an atom would be drawn and written as. The number is read as every door reads a whole number (`units.whole_number`) |
| `is_atom(label, symbol)` → bool | **is this atom that element?** `is_atom("Au1", "Au")` is True. The one way to ask — a bare `el == "P"` says a labelled species is not phosphorus, and writing `el.capitalize() == sym` to fix that makes `CA` calcium again |

**A file holds the name; the pair keeps the label.** A geometry file has one
column for an atom's species, and every reader of it takes that column as an
element symbol — ASE's `.xyz` reader refuses `Au1`, and PDB's element field is
two characters. So the structure codec writes each atom by its label's name
(`Au1` is written `Au`; `Structure.chemical_symbols`, the label split and the
name never resolved or folded), and the sidecar carries the labels when one is
not its name (`species_labels`,
[`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 1); the codec's
read puts them back, refusing a label whose name is not the atom its geometry
file holds. `split_species_label` is `structure.py`'s for this reason: the
codec travels into a PySCF run, which saves its geometries through it, and
nothing it imports may reach further. Where an engine is handed the label, it
is the label — SIESTA's `ChemicalSpeciesLabel`, and the pseudopotential SIESTA
opens for it, `<label>.psml`
([`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) § C1a).

**An element denotes Z ≥ 1.** The table the name is looked up in, ASE's, also
lists `X`, its dummy atom at Z = 0. `X` is a placeholder, not an element, and
it is refused like any other name that is not one: written into a SIESTA deck
it is `1 0 X`, a ghost species, and in an electron count it adds nothing.

**No case correction, anywhere.** Folding two letters is how `CA` becomes
calcium and `CO` becomes cobalt — both real elements, so the result is a wrong
structure that no later check can catch, because nothing records that a guess
happened. A name we cannot look up is a question for the user; the error carries
the correction so they can apply it knowingly.

This costs nothing on file input, because **the format readers have already
decoded**. `from_xyz` is `ase.io.read`, whose `get_chemical_symbols()` is
canonical; the PDB reader decodes columns 77-78, whose convention *is* uppercase
(every two-letter element in this repository's corpus is written `MG`, `NA`,
`CL`, `MN`, `CD`). Decoding a format is not correcting a user. What arrives here
un-canonical is what a **person typed**.

> **The boundary rule** (user ruling, 2026-09-09): *a file is authoritative and
> we do not touch what it says; we gate at **create / add / modify**.*

**A caller emitting an engine input must let the `KeyError` propagate.** A
species with no element is not something a calculation can run, and the
alternative — quietly writing `Z=0`, which SIESTA accepts as a ghost species —
means the run starts and is silently wrong. One door is what keeps every
emitter from writing `Z=0` for a label it cannot resolve.

Emission is gated on `validate`, so the readable message comes first:
`validation.chemistry.check_species_labels` reports an unresolvable label as an
**error** (blocking) and a label that resolves but is not itself a symbol
(`Au1`) as **info** — said once,
not warned about on every run of a deliberate setup.

### 3a. The species ORDER — one rule, every engine *(decided 2026-09-23)*

A deck lists its species in some order, and that order fixes which **index**
each element gets in `%block ChemicalSpeciesLabel` — which in turn fixes the
orbital ordering inside SIESTA's `.DM` and `.TSHS`. Two runs that order
species differently write files the next stage cannot read correctly
([`engines/transport.md`](?doc=engines/transport.md) § 2a.13 classes it a SHARED, binding value).

Two emitters ordering species by two rules give one structure `H, C, S, Au`
in one deck and `Au, C, H, S` in the next — so there is one rule.

**THE RULE.** Start from atomic number, then place hydrogen the way a chemist
writes it. Three cases, in this order:

1. **Carbon present** → hydrogen right after carbon, the rest by Z — a
   species lighter than carbon (Li, Be, B) stays ahead of it. The organic
   convention, and it **wins outright**: methanol is CH₄O and acetic acid
   C₂H₄O₂, never HC…
2. **No carbon, but a group VI or VII element present** (O, S, Se, Te, Po ·
   F, Cl, Br, I, At) → **hydrogen first**, where its atomic number already puts it.
   H₂O, HF, HCl, H₂S, HNO₃ — hydrogen is the electropositive partner here and
   is written first.
3. **Neither** → hydrogen goes **last of the light elements**, immediately
   after its anchor: nitrogen if present, else the lowest-Z species that is
   not hydrogen. NH₃, B₂H₆, SiH₄.

Ties inside the atomic-number sort keep first-seen order, so `Au1` and `Au2`
stay distinct and stay as the file listed them. Matching is on the ELEMENT a
label names, never the label text, so `H1`/`H2` are both hydrogen and move
together — landing after the **last** anchor label, because hydrogen belongs
after the carbons as a group rather than between `C1` and `C2`.

| | which case | the order |
|---|---|---|
| Au–BDT–Au `{Au,C,H,S}` | 1 — carbon wins over the sulfur | **C, H, S, Au** |
| methanol `{C,H,O}` | 1 — carbon wins over the oxygen | **C, H, O** |
| water `{H,O}` · HF · HCl · H₂S | 2 — group VI/VII | **H, O** · **H, F** · … |
| nitric acid `{H,N,O}` | 2 — the oxygen decides, not the nitrogen | **H, N, O** |
| ammonia `{H,N}` | 3 — anchor N | **N, H** |
| diborane `{B,H}` · silane `{Si,H}` | 3 — anchor is the lightest non-H | **B, H** · **Si, H** |
| a gold lead `{Au}` | no hydrogen | **Au** |

**Why it is shaped this way.** It is the electronegativity ordering chemical
formulae use *(source needed)*: hydrogen leads when it is the electropositive
partner (against a chalcogen or halogen) and trails when it is not (against
boron, carbon, nitrogen, silicon, a metal). Carbon overrides because organic
formulae are written in the Hill order [Hill1900] and a reader expects `C`
first in anything with a carbon skeleton *(user, 2026-09-23)*.

**WHERE THIS APPLIES — and where it deliberately does not.** The rule
governs every place a species list is **declared for an engine or listed for
a reader**, and nothing else.

| site | uses the rule? | |
|---|---|---|
| `siesta/input.py` | ✅ | the SIESTA deck's `ChemicalSpeciesLabel`, asked of the one entry — no wrapper: a second name for one answer is how a second rule appears |
| `transport/transiesta.py::_emit_geometry` | ✅ | every transport stage, **override included** — it takes the config and hands `species_order` to the one entry |
| `describe.pseudo_species`, `prep`'s pseudopotential copy | ✅ the default | they copy one file per species, an order nobody sees, so they ask the one entry without the override |
| PySCF's emitters | — | they write atoms in the structure's own order and declare no species table. Nothing to order |
| **`Structure.formula`** | ❌ **never** | it is an **identifier**, not chemistry: compared for equality, normalised into a run id ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 2.0a) and recorded in `task.json` as a witness. Its own docstring says so. Re-ordering it would change every run id, and the alphabetical order is what makes it a stable key |
| `chemistry.analyze_structure` | ❌ | its sort exists to make a **pick** deterministic — the first open-d metal decides the detection table's row (`electronic_state.recommend`), and a frozenset's hash order varies per process. Reordering would change which metal decides, for no gain |

**The test that distinguishes them:** is this list *shown* — to an engine as a
declaration, or to a person as a list of elements? Then it is species order.
Is it an identifier, a lookup key, or an iteration whose order only needs to
be stable? Then it is not, and forcing the rule on it would be churn.

**The person may override it.** `species_order` is a catalogue row
(`engine_key = "(molbuilder: the order of the ChemicalSpeciesLabel block)"`); set, it
is honoured verbatim, and the rule above is the default beneath it. The
override is resolved **inside the one entry**: the two deck writers
(`siesta/input.py`, `transport/transiesta.py`) hand it the person's
`species_order`, and no emitter orders species itself.

An override that omits a species the structure uses is refused by the one
entry, naming it, before any deck exists: *"species_order does not list X,
which this structure contains"* — for the SIESTA and the TranSIESTA decks
alike. Both write their species, lattice and coordinate rows through one
writer, `siesta/deck_lines.py`.

`chemistry.species_order(elements, override=None)` is **the one entry** — the default rule and the person's override resolved in one place. Nothing else derives a species list.

### Not this namespace

`CA` is an alpha carbon as a **PDB atom name** and calcium as an **element
symbol**. The two share strings and nothing else. Atom names and residue names
are carried verbatim (`Structure.atom_names`, `Structure.residue_names`) and
never reach `resolve_element`. The PDB reader's own element-column rules are
[`model/structure.md`](?doc=model/structure.md) § 2.3.

---

## 4. Geometry cleanup & properties

| Function | Purpose |
|---|---|
| `min_nonbonded_contact(struct, search_radius=2.5)` | closest approach between atoms in **different** residues — a steric-clash probe; returns `(distance, i, j)`, or `(None, None, None)` when there are no residue labels (intra-residue contacts are bonds, not clashes) |
| `steric_clash(struct)` → `(d, i, j)` or `None` | the closest inter-residue contact when it is a steric clash — below `CLASH_CONTACT_A` (1.3 Å), a real steric overlap: below the tightest legitimate contact between residues (a peptide bond, 1.33 Å as built, 1.36 Å after UFF; an adjacent-residue H–H in a nucleic acid, about 1.5 Å; a Watson–Crick hydrogen bond, about 1.8 Å); `NEAR_COINCIDENT_A` (1.0 Å), nuclei almost on top of each other, is the explosion risk — what makes the first SCF step blow up; a merely tight contact above it the DFT relaxation clears. What the check after a nucleic-acid or peptide build says (`validation.builders`) and `build_dna`'s relief asks; a SMILES's molecules are measured by their van der Waals radii instead (`van_der_waals_radius`, [`engines/builders.md`](?doc=engines/builders.md) § 6) |
| `backbone_links(struct)` → `{(chain, r): BackboneLink}` | each nucleotide's link to the one before it in its chain (`residues.nucleobase` says which residues are nucleotides): residue *r*'s P to *r* − 1's O3′, its `distance`, and two answers asked nowhere else *(the user, 2026-12-04: "Two questions, two words")*: whether it is `linked` — bonded by the bond rule (`bonded_within`, `bond_reach("P", "O")`, 2.08 Å), which the orientation check and `relieve_clashes` read — and whether it is `stretched` past what a builder makes (`BUILT_O3P_MAX_A`, 1.80 Å), which 3DNA's and AmberTools' self-check reads ([`engines/builders.md`](?doc=engines/builders.md) § 2) |
| `relieve_clashes(struct, steps=1000)` → Structure | nudge atoms apart to remove steric clashes: OpenBabel's UFF, every perceived inter-residue bond but the backbone (a peptide bond, a linked O3′–P) deleted first, then steepest descent and conjugate gradients, so the overlapping atoms repel instead of staying pinned. It only clears the near-coincidence; the DFT relaxation does the rest — the duplex's clash relief and a peptide's Minimize ([`engines/builders.md`](?doc=engines/builders.md) § 3, § 5); OpenBabel missing is `BackendUnavailable` (`missing="openbabel"`) |
| `TOOLS`, `require(missing, *, needed_for, module=None)`, `van_der_waals_radius(label)` | the Python packages a builder imports, one table by their `missing` name (each one's name and the module that proves it is here), and the one door that imports one or raises `BackendUnavailable` naming it, what needs it and that it is one of the host env's packages (`INSTALL_TOOLS`, raised with `env="host"`; the build door adds the command that installs it, [`engines/builders.md`](?doc=engines/builders.md) § 1); an element's van der Waals radius (ASE's table, [Bondi1964] and [Mantina2009]; RDKit's for the elements it lacks), what a SMILES's overlapping molecules are measured against ([`engines/builders.md`](?doc=engines/builders.md) § 6) |
| `ETKDG_SEED`, `embed_conformer(mol, seed)`, `molecules_to_structure(elements, positions, molecules, *, pdb, title)`, `rdkit_to_structure(mol, *, title)` | the one RDKit embedding recipe (ETKDGv3, then a random-coordinates retry, the seed pinned) and the one conversion of an embedded molecule to a `Structure` — each molecule its own residue by the engine's own split, each atom its PDB record where the engine carries one — RDKit's (a SMILES's, an RDKit nucleic acid's) and OpenBabel's ([`engines/builders.md`](?doc=engines/builders.md) § 6) |
| `with_atoms(struct, added)` | the structure with atoms added, each `(i, element, position, name)` in the residue and chain of atom `i`, after that residue's last atom — what a builder adds to what it built (a hydroxyl's hydrogen, 3DNA's third phosphate oxygen), joined through `Structure.concat` / `take`, which carry the structure's other facts |
| `BOND_RADII_FACTOR`, `covalent_radius(label)`, `bond_reach(a, b)`, `Bond`, `bonds_of(elements, positions, *, cell=None, axis_kinds=None)` | **the bond rule**, § 4a |
| `estimate_partial_charges(struct, total_charge=0.0)` | heuristic per-atom partial charges over the bonds of the one rule, § 4b |
| `estimate_dipole_moment_debye(struct, …)` | the molecular dipole moment, in Debye, taken about the centre of mass: an ion's dipole depends on the origin ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 4a.5), and the centre of mass makes the number independent of where the molecule sits in its box |

### 4a. The bond rule — covalent radii × 1.2

*(the user, 2026-11-28: "Covalent radii × 1.2"; 2026-12-04, for the charge
rules: "One rule: radii × 1.2")*

**The rule.** Two atoms are bonded when closer than
$(r_a + r_b)\times$ `BOND_RADII_FACTOR` (1.2) — `bond_reach(a, b)`, one
pair's reach. Each element's covalent radius is ASE's table
(`ase.data.covalent_radii`, [Cordero2008]); `covalent_radius(label)` answers
it, `None` for a label naming no element.

**The calls.** `bonds_of` gives every bonded pair, $a < b$, in order, each a
`Bond(a, b, image_ang)` — `image_ang` the lattice translation of $b$'s image
the bond reaches, in whole lattice steps, `(0, 0, 0)` inside the cell.

- **Where no axis repeats**, bonds are found by a neighbour search, so a large
  structure pays for its bonds alone.
- **Given a `cell` and its `axis_kinds`**, a pair's separation is its nearest
  image's along the axes whose images are the structure's own (which those
  are: [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 2;
  `cell.nearest_image`, the one image rule), one bond per pair; none given,
  the positions as they stand.
- An atom at no finite place bonds nothing; a label naming no element is
  refused by name.

**Who asks it.** The bonds a vibration's bond check reads
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①), asked where a
vibration's result is read (`SpectraResults.vibration`, which hands the bonds
to `vibration` — a module that travels beside a job and holds no table);
every charge rule's neighbours (`bonded_neighbours`: the phosphate rule, its
metal reading and the quaternary ammoniums, § 1; the phosphate protonation,
§ 2; the partial charges, § 4b, `estimate_partial_charges`); and the AMBER
builder's methylene fix ([`engines/builders.md`](?doc=engines/builders.md) § 5).
**Not** the page's sentence under the viewer, whose nearest-neighbour
yardstick is [`web/spectra.md`](?doc=web/spectra.md) § 4.2's.

**Its measured cases — this rule's one home:**

| pair | kept below | the case it must hold |
|---|---|---|
| C–O | 1.70 Å | methanol's 1.41 |
| Au–S | 2.89 Å | — |
| Au–Au | 3.26 Å | the bulk's 2.88 — a factor of 1.0 would lose it (2.72) |
| H–H | 0.74 Å | two hydrogens on one carbon, at 1.78, out |
| S–H | 1.63 Å | a cysteine's 1.34 |
| S–S | 2.52 Å | a disulfide's 2.05 |

### 4b. Partial charges — `estimate_partial_charges(struct, total_charge=0.0)`

Heuristic per-atom partial charges from electronegativity gaps over the bonds
of the one rule (`bonds_of`, § 4a):

- **Each atom's electronegativity** is Pauling's, read by its element (`O1`
  an oxygen): Pauling's scale as Allred revised it [Allred1961], OpenBabel's
  table value for value. An element with no value — He, Ne, Ar, Rn, Pm, Eu,
  Tb, Yb, and Lr onwards — moves no charge.
- **Each bond** whose electronegativities differ by $\Delta\chi$ moves
  $1 - e^{-\Delta\chi^2/4}$ of an electron — Pauling's ionic character of a
  bond [Pauling1960] — to its more electronegative atom, capped at 0.5 e.
- **A metal's bonds share one bond's worth** *(the user, 2026-12-04: "Share
  one bond's worth")*: a metal (an element outside `NONMETALS`) gives its
  charge once, not once per contact, so its bonds together move at most what
  its strongest one alone would, scaled down alike. Lithium fluoride keeps its
  bond's 0.5 e (3.7 D at 1.56 Å); a sodium over a benzene ring moves one C–Na
  bond's worth across its six.

---

## 5. Not here — the scientific-correctness machinery

`chemistry.py` also decides whether a *calculation setup* is physically valid.
That is a **science** concern, documented in `science/`, not the data model:

| Function / type | What it decides | Doc |
|---|---|---|
| `check_spin_charge_parity(struct, charge, unpaired)` | is the (charge, 2S) pair electron-count-consistent? | [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) |
| `detect_transition_metals` | which transition metals are present (the basis-adequacy check) | — (its check: `validation/pyscf.py`'s basis adequacy for transition metals) |
| `explain_metal_spin` | what a count means for a metal centre, in words | [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) |
| `analyze_structure(struct)` → `ChemistryAnalysis` | the structure's facts — the metals that bear on its spin and their usual spins — that the electronic state decides from | [`science/validation.md`](?doc=science/validation.md) · [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a |

Keeping the correctness half in `science/` means a reviewer checking whether a
default is scientifically defensible reads it alongside the other validation
contracts, not buried in a data-model helper doc.
