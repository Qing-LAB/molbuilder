# Brief — which past version bumps were actually needed

Repository: /home/qqing/molbuilder (molbuilder, a molecular-calculation toolkit). Read-only audit.

## Why

The person who owns molbuilder (2026-12-11): "i am just tired of keep version incompatibility while nothing
really impacts calculation. this is the basic idea of having meta data separated"; "all old calculation has
nothing wrong and yet i can't open neither can i parse. this is so stupid"; "you need to logically revisit
previous bumps of versions and see which ones are actually necessary/incomptable".

Today every persisted file family has a version (`molbuilder/<name>@<major>`, or a bare integer for
`.molstruct.json` and `.spectra.json`), and a reader refuses every file of another major WHOLE — so an old
calculation whose results mean exactly what they meant cannot be opened or parsed. The coming change reads by
key: a version becomes a note, and a key is refused (or translated) only where its MEANING changed. This audit
produces the evidence: for every past bump, what it actually changed, and whether that change makes an older
file's keys mean something else.

The registry of families, their current versions, owner modules and the "way on" table:
`docs/execution/job-contracts.md` § 6.1 (lines ~1431–1642). Read it first.

## The question, for every bump of every family in your part

For each version step (`@N` → `@N+1`, or bare integer N → N+1), find what changed and put it in one category:

| cat | what changed | does an older file mislead a reader? |
|---|---|---|
| A | a key ADDED (optional or required) | no — an older file simply lacks it; said missing |
| B | a key REMOVED / retired (nothing reads it any more) | no — ignored or noted |
| C | a key RENAMED or MOVED, same meaning (mechanical) | no — readable under the old name/place |
| D | SAME NAME, CHANGED MEANING: unit, index base (0/1), atom order (engine vs user), coordinate origin/frame, definition of a share/tolerance/weight, sign, normalisation | YES for that key only — the one real incompatibility |
| E | a reshaping that is not mechanical (a fact split, merged, or now computed differently) | say what an older file would give, and whether it is wrong or only incomplete |
| F | nothing in the content changed (a re-stamp, a stricter check, a renamed file name/schema name, bumped "to be safe") | no |

Then, per bump: **who reads the affected key** — a calculation (prep, a deck/emitter, an engine run, a
calculation's later stage), or only reading doors (pages, export, parse, postprocess). And a **verdict**:
"needed" only for D (and E where an older file's value would be WRONG, not just incomplete); otherwise
"not needed". For a "needed" bump, name exactly which keys are affected, so every other key of an older file can
still be read.

Known examples of D, to calibrate: a template's optical settings whose unit became the catalogue's at
`template@3` ("an older one's numbers would read otherwise than they were written"); atom indices that went from
1-based to 0-based (`index_1based`); a list in engine order then user order (`listed_by`); coordinates in another
origin (the engine offset's frame).

## Sources (facts only — cite commit hashes; "I don't know" where it cannot be determined)

- The version constant in the owner module, and its history: `git log -p -S '<constant or schema string>' -- <file>`
  or `git log -L`. Each commit message (they are long and descriptive) and its diff.
- `docs/process/changelog.md` — one row per release, saying what each release changed (search the schema name).
- The family's own document's version history, where it has one (e.g. `docs/model/structure-molstruct.md` § 2
  *Version history*; `docs/model/datafiles.md`; `docs/engines/vibration.md` § 6; `docs/engines/transport.md`
  § 2a.12; `docs/engines/template.md`; `docs/execution/job-request.md` § 8).
- `docs/archive/` review records, when a bump's reason is unclear.
- A translation, where one exists (`jobset migrate`, a reader's `former` names) — say what it translates.

## Rules

- READ ONLY. No edits to the repository, no `git checkout`/`git restore`/`git stash`, no commits. Never `rm`.
- Do not open anything under `projects/` (the person's data).
- Write your result to ONE file: the path given in your prompt. Nothing else written anywhere.
- Plain words. A cause or a meaning you did not read in the source is "I don't know", never a guess.
- Do not propose designs; report what each bump changed and the verdict.

## The output file

Per family: one line on how its reader treats an older file today (refused whole? translated?), then a table:

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |

Then a short summary at the end: per family, how many steps, how many needed, and the needed ones in one line each.

Your final message (the report back): the summary only — counts and the needed bumps, one line each — and the
output file's path.
