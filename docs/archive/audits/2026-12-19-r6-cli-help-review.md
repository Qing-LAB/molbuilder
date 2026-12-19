# 2.114.2 review record — the CLI's help true to every verb

Release 2.114.2 (2026-12-19). The person, 2026-12-18: "make sure help of all verbs used in cli now is also kept up-to-date".
An audit of the 62 commands' help (2026-12-18) found 14 defects: 2.112.2 fixed three on `prep`/`launch`/`summarize`, the `jobs`
releases kept their verbs' help true, and this release fixes the rest — `describe --stage-strategy` and `--psml-lib`, `watch
parse`/`tail`, the notebook tab's name, `validate --pretty`, `modify`'s example, `auth-setup`'s re-run, `envs validate`'s exit,
`serve start`'s pidfile and logs, the `jupyter` group's supervisor, `serve foreground --debug`, `serve stop`. Each claim was
checked against its code and chapter before its help was changed.

## Review — one notes reader, then a reader of the fixes

**Lesson:** a help states a rule's scope or it overclaims — the pseudopotential refusal belongs to a SIESTA calculation
described from its structure, not to every SIESTA calculation; and a path in a docstring stays on one line, or click's wrap
puts a space in it.

| # | finding | verdict |
|---|---|---|
| 1 | `serve start --help` printed `$XDG_RUNTIME_DIR/ molbuilder` (the literal split across source lines) | fixed — one line |
| 2 | `--psml-lib`'s refusal sentence overclaimed: a transport is refused later, at prep | fixed — *described from its structure*, the help and the changelog |
| 3 | `envs validate`'s *1 otherwise*: some failures exit 2 | fixed — *1 when one fails* |
| — | the CLI test caught a flag marked as a command (``--no-supervise``) | fixed before the review |

Tally: 3 findings in = 3 fixed. The reader of the fixes: none.

## Tests

Help text only: no outcome to test. `tests/test_cli.py` guards (every command a help names runs; every command answers
`--help`), passing.
