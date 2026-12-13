# Which version bumps were needed — the audit of 2026-12-11

**Why** *(the user, 2026-12-11)*: "i am just tired of keep version incompatibility while nothing really
impacts calculation. this is the basic idea of having meta data separated"; "all old calculation has nothing
wrong and yet i can't open neither can i parse. this is so stupid"; "you need to logically revisit previous
bumps of versions and see which ones are actually necessary/incomptable".

**How**: four read-only readers, one per group of families, each given [`brief.md`](brief.md): for every version
step of every persisted family, what the commit that made it changed (its message and diff, the changelog row,
the family's own version history), sorted into one kind — a key added, removed, renamed or moved, a kept key whose
meaning changed, a reshaping, or nothing in the content — and who reads the key: a calculation (prep, a deck, a
run, a later stage) or reading doors only. A step was **needed** only where a kept key's meaning changed so that
an older file would be misread. Every "needed" verdict was then read again in its commit by the lead.

| group | file | steps | needed |
|---|---|---|---|
| the structure files — the pair's sidecar, slot provenance, a vibration's frame set | [`structure.md`](structure.md) | 19 | 1 (the composed junction's order before v14; slot provenance @2 only its marker) |
| setup, prep and machine records — task, template, job set, prepared-with, environment, the run index | [`setup.md`](setup.md) | 10 | 1 (`template@3`'s two optical values, Ry → eV, each item stating its unit) |
| the vibration's results and data files | [`vibration.md`](vibration.md) | 47 | 6 |
| the transport's results and data files | [`transport.md`](transport.md) | 36 | 8 (all corrections a `jobset summarize task` writes again) |

About 112 steps; 16 changed what a kept key means; 7 more such changes shipped with no step at all. What blocked
old calculations was no meaning change but the strictness: the structure pair read at one version since 2.87.0
(no key changed), and the reading doors opening a calculation through the door that needs its current template
and plan.

**What it decided**: [`execution/job-contracts.md`](../../../execution/job-contracts.md) § 6.1b — every file read
by key at any version, the version a note; acting doors need only the keys they use; the versions frozen, a
version moved only when a kept key's meaning changes with no other way in the file to say it; the table of the
keys whose meaning changed and the list of former names, both from this audit.
