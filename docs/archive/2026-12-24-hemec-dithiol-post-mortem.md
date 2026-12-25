# The hemeC-dithiol post-mortem (2026-05-22)

This is the account of the 2026-05-22 incident in which a PySCF run of
hemeC-dithiol took the engine's silent `(0, 0)` charge and spin. Until
2026-12-24 it was § 2.3 of
[`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md).
It moved here whole in the documents review of that day (F#R10), because it
is a dated story inside a contract. Its lesson is kept in two sentences in
that chapter's § 2.5. The guards that close each gap are that chapter's
§ 2a (ES8: a blank is decided and shown, and a metal's decision is warned
until stated; ES9: a stated closed shell where the structure implies an open
one is reported) and § 2.5 (the chemistry card). The names below are of
their time and no longer exist in the code: `SpectraConfig`, the spectra
settings of 2026-05, and the Build tab's PySCF emitter. The flowchart says
what happened then, in the past tense.

---

### Post-mortem: hemeC-dithiol (2026-05-22)

The bug surfaced when the user ran hemeC-dithiol (an Fe-**porphyrin** — the flat
macrocyclic ring that cages the iron in heme — with two **thiol** (–SH) side
chains) through PySCF spectra. It was a chain of small gaps that lined up — each
link is now broken
([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
§ 2.5):

```mermaid
flowchart TD
    A["SpectraConfig (2026-05; since removed)<br/>had no charge/spin field"] --> B["gto.M(...) fell through to<br/>PySCF's (0, 0) default"]
    B --> C["forced the molecule to closed-shell S = 0<br/>— but Fe(II) 4-coord porphyrin is S = 1"]
    C --> D["SCF converged to a fictitious low-spin state<br/>(unphysical orbital occupancies)"]
    D --> E["~10 eV/Å forces on a structure<br/>already at equilibrium"]
    A -.->|"no open-shell-metal check<br/>in the spectra preflight"| D
    A -.->|"no spin field on the form<br/>→ no advisory shown"| E
```

- **Symptom** — forces ~10 eV/Å on a structure already near experimental
  equilibrium.
- **Root cause** — `SpectraConfig` had no `charge` / `spin` fields, so the
  spectra script's `gto.M(...)` (PySCF's molecule constructor) silently used PySCF's `(0, 0)`
  default. Fe(II) in
  a 4-coordinate porphyrin (no axial ligands within bonding distance in the
  user's geometry) is intermediate-spin S=1 (`spin=2`), not closed-shell S=0. The
  SCF converged to a fictitious low-spin state with unphysical orbital
  occupancies — hence the enormous gradient.
- **What enabled the silent failure** — three compounding gaps: (1) the config
  field didn't exist; (2) the spectra engine's preflight had its *own* check list
  that omitted the open-shell-metal rule (it ran only from the Build tab's
  PySCF emitter); (3) the user had no form field to specify spin. Silent wrong
  default + no input surface + no surfaced advisory = the worst combination.
- **What guards it now** — every form carries the electronic state's items; a
  blank is decided by `electronic_state` and shown on the chemistry card before
  anything runs; a count a metal decided is warned until stated (ES8); a stated
  closed shell on an open-shell structure is warned (ES9) —
  [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
  § 2a, § 2.5.
