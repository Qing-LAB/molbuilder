# F12 fix 52 (R3f, the web server, 2.98.4) — the review

**Verdict: closed with 2.98.4.** `r2-9`'s items, one door each: the checkpoint routes answer by the owner's class; the
orientation words, the lattice references, a machine's name and label, the email key, the rate-limit defaults, the report
envelope, the listener's path, the citation syntax, the sign-in kinds, the address rules and the yes-words each at one
home; the web file write's overwrite, rename and merge branch deleted (the user's yes). Task setup's Preview and Prep run
in a process of their own with the code on disk, one prep of a calculation at a time, the wait counted on the cover
(the user's design, `task-setup.md` § 11.2). The This machine tab lists every report the listener received.

The lessons, in the user's words: **"better include details of the implementation in the document … for developers"** —
both of round 2's defects (the lock in a folder removed at logout, the count drawn under the busy cover) would have shown
on the chapter's page had it said where the file lives and where the count is drawn. And **"since you already have the
filter, why … filter before the filter"** — a page with a filter is sent everything; the server narrows nothing before it.

## Round 1 — 4 readers (correctness ×2, one-home, notes-and-tests)
Correctness A (CA), correctness B (CB), one-home (O), notes-and-tests (N). Explained to the user before any fix; the
user kept Prep's process with the seconds counted and prep safe from a lost connection or a second click ("In the page
display correct waiting/counting sec so user knows to wait. And you also need to make sure lost connection or repeated
clicking will not lead to breaking prep"), kept the wizard's prompt, and: "Yes, apply them".

| id | finding | verdict |
|---|---|---|
| CA-1 | Prep in its own process costs 3–5 s a click, not the 0.4 s § 11.1 said | fixed — the cost measured and stated; the wait counted; one prep of a calculation at a time; a lost connection said |
| CA-2 | the child imports molbuilder from the environment's path, not the server's tree | fixed — the server's code folder first on the child's path |
| CB-1 | `vibration.md` names the deleted `extract_citation_keys` | fixed |
| CB-2 | a stale comment in `doc_indexes` | fixed |
| CB-3 | the Microsoft sign-in lowercases instead of asking `email_key`; "lowercased" in `admin.py` and `access-control.md` | fixed |
| CB-4 | the intended changes said `DLMF` and `vanSetten2018` gain "cited by"; only `Mills1972` changes | accepted — the changelog says `Mills1972` alone |
| O-1 | `web-api.md`'s checkpoint rows stale (blank input, `deep=on`) | fixed |
| O-2 | `engines/overview.md` and `job-contracts.md` still say the web write merges a deck's block | fixed |
| O-3 | `architecture.md` § 2.2 lacks `prep_process` | fixed |
| O-4 | `LATTICE_REFERENCES` not read by the table's reader or the spacings route's first refusal; the slab panel's own list | fixed; the slab panel's list later (R4, the pages) |
| O-5 | `form_prefix` cites § 1.3, is missing from the engine record's list, and `test_web.py` spells the prefixes | fixed |
| O-6 | #19: the interactive prompt still refuses an empty allowed list, where the brief said the wizard takes one | left as is — the user kept the prompt; the claim narrowed (the test retired in round 2) |
| O-7 | the Prep route answered a refused file itself; the answer's words spelled in two modules | fixed — one module writes and reads them; the edge answers the file |
| O-8 | `_rsync_host` beside the command line's bracket rule | fixed — `serve_daemon.url_host` |
| O-9 | pass-through wrappers `cli._is_loopback_host`, `build._machine_named` | fixed — removed |
| O-10 | names: `_modify_words`, `_on_usr1`/`_on_usr2`, `prep_process.run`, the rate limiter's pointer, the AXES note, `_words` | fixed |
| O-11 | copies beyond this release's items: the CLI's orient defaults and the pages' centre words; the parser's directory sentence; the page side of #6 | later (R4) |
| O-12 | `jobset/commands.py`'s "runs directly on this machine" beside `label_of` | left as is — a sentence, not the page's label |
| N-1 | `TestCitedKeys` fails on 2.98.3 at its import and claims the index | fixed — a References-index test failing on 2.98.3 at its assertion; the docstring true |
| N-2 | `watch tail`'s per-tick trajectory check never fires | fixed — removed |
| N-3 | page scripts' false comments (`api.js`, `state.js`) | later (R4, with #6's page side) |
| N-4 | a weak checkpoint assertion; the prep test's docstring; the plan's wording | fixed |
| N-5 | untested: Prep's 500 for a failed write, its 400 for a refused file, the watch verbs' refusal | left as is — untested; the refused file's guard added in round 2 |

Tally (counted from the table): 23 rows — fixed 17, accepted 1, left as is 3, later 2.

## Round 2 — 4 new readers (correctness, one-home, notes-and-tests, pages)
Correctness (C2), one-home (O2), notes-and-tests (N2), pages (P2). Explained to the user before any fix. The user:
"better include details of the implementation in the document? … for developers" — `task-setup.md` § 11.2 written
first; the count on the cover, the lost-connection words, the refusal's ledger line, the two retirements, and "Yes,
apply them".

| id | finding | verdict |
|---|---|---|
| P2-1 | the count drawn on the status line under the busy cover, which no one can read | fixed — on the cover, `pageBusy.say` |
| P2-2 | the lost-connection words false when the request never reached the server; a Preview does not show what a Prep wrote | fixed — words true either way; reload the page |
| C2-1 | the lock in the session's runtime folder, removed at the last logout: every Preview and Prep a 500 | fixed — the state folder |
| O2-1 | the lock's file named outside `config_dir`; the configuration chapter misses it | fixed — `config_dir.locks_dir`, `prep_lock`; placement rows; § 2.1d |
| O2-2 | the child climbs to the install root; the notebook's path rule written again | fixed — `molbuilder.source_first`, asked by both |
| O2-3 | `serve_daemon`'s "stdlib only" header | fixed |
| O2-4 | `label_of` / `name_of` collide with other doors | fixed — `machine_label` / `machine_name` |
| O2-6 | `web-api.md`: the catch-all line, the Prep row's new answers, § 1a's three-second rule | fixed |
| O2-7 | a doubled import; the lattice reader's last hand-spelled columns | fixed |
| C2-2 | the lock's refusal writes no ledger line and says "preview again" at the terminal | fixed — its line written; "then try again" |
| N2-3 | `architecture.md` names no floor for `prep_process` | fixed — floor 7 |
| N2-4 | the server's stderr test: its premise gone | fixed — retired (the user's yes); `_each_warning_once`'s note true |
| N2-5 | the page test leaves an order to time | fixed — the request held at the network |
| N2-6 | the entry-builder test pins only an absent rule | fixed — retired (the user's yes) |
| N2-8 | `vibrational_analysis` declares it travels with `methods` | fixed |
| N2-9 | `_words` blames the operation for the route's refusal | fixed |
| N2-10 | a docstring names the removed overwrite | fixed |
| N2-11 | part of the citation test cannot fail | fixed — a key-shaped link |
| N2-12 | the two-preps test claims a failure 2.98.3 did not show | fixed — the measured one |
| N2-13 | no test of a file a Prep cannot read | fixed — a guard (passes on 2.98.3, said) |

Tally (counted from the table): 20 rows — fixed 20.

## The last reader — 1 new (round 2's fixes, against § 11.2)

| id | finding | verdict |
|---|---|---|
| L-1 | a Preview's shared lock on a file opened for writing fails on NFS | not a defect — not the user's road (the user: "I don't give a fuck for NFS") |
| L-2 | `projects.md`'s list of the cover's calls lacks `say` | fixed |
| L-3 | `plan.md` names `label_of` / `name_of` | fixed at the plan's rewrite |

Tally (counted from the table): 3 rows — fixed 2, not a defect 1.

## The This machine reports — 1 new reader
The user: "i never can see the report from the 'this machine' tab". Measured on the user's server: 255 reports kept
under the name the key was issued to, and the tab asked for the signed-in email's file. The user: "since you already
have the filter, why the fuck do you have to filter before the filter" — every report sent, the filter the one
narrowing. The reader's findings explained before any fix; the user: "Send all", "Show the name".

| id | finding | verdict |
|---|---|---|
| R-1 | the new test fails after the first reports test in one process (a cached log file) | fixed — the cache cleared, as the listener's tests do |
| R-2 | the server still cut the list to the newest 200 before the filter | fixed — every report sent |
| R-3 | the path rules' text and a dead test input still name `?user=` | fixed |
| R-4 | `this-machine.md`: "the key is issued to the email you sign in with", untrue | fixed — the name typed in *Issue to* |
| R-5 | the filter's hint; the card never shows whose key sent it | fixed — the hint; the name on the card |
| R-6 | "the file" for every person's file; a comparison that is always true | fixed |

Tally (counted from the table): 6 rows — fixed 6.

## The final reader — 1 new (the last fixes and the release's notes)
Explained to the user before any fix; the user: "Read them too".

| id | finding | verdict |
|---|---|---|
| F-1 | the changelog said a blank checkpoint note is shown beside its field; the page never sends one | fixed — said as the route's answer, under *Underneath* |
| F-2 | "the new tests fail on 2.98.3 at their checks" — guards and moved tests pass there, two fail at their import | fixed — the tests of each fix said so; the guards and moved tests said to pass |
| F-3 | the tab read each person's current file only, not the older ones rotated beside it | fixed — read too (the user's yes); a test of a rotated file |
| F-4 | "the list follows the file" in the chapter and the tab's hint | fixed — "follows what arrives" |
| F-5 | § 4.1 said each row shows the summary line; it shows when a card opens | fixed |
| F-6 | "§ 11.2 written before the code" — before round 2's fixes | fixed |
| F-7 | two counts measured before the last fixes, unsaid | fixed — the order said |
| F-8 | the name on each card and the filter matching it untested | fixed — a page test |

Tally (counted from the table): 8 rows — fixed 8.

## Untested, said
Prep's 500 for a failed write, and the watch verbs' refusal of a file that is no trajectory.
