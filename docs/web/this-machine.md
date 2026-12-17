# This machine — the tab that holds the secrets

**Role:** contract
**Domain:** web

**Companions — the contracts this surface is built against, and where the two
disagree those win:**
[`execution/run-reports.md`](?doc=execution/run-reports.md) § 1 — the split this
tab exists to keep, § 3 the channel format, § 3.1 the surface itself, § 4 the
listener;
[`ops/access-control.md`](?doc=ops/access-control.md) — the gates every route
here sits behind, and § 8 rule 3, *identity is borrowed, never stored*;
[`web/task-setup.md`](?doc=web/task-setup.md) § 9b — the card that ticks the
names this tab defines;
[`web/web-api.md`](?doc=web/web-api.md) § 4 — the routes;
[`web/ui-contract.md`](?doc=web/ui-contract.md) — the sheet layering and the
`tm-` prefix.

**What this tab is for, in one sentence.** Every other tab is about a
calculation; this one is about **the box you are signed in to** — what its
notification channels are, and whether it is receiving run reports — and it is
the only surface in molbuilder where a secret is typed.

---

## 1. Why it is a tab and not a card

It is a tab and not a Task setup card, for three reasons:

- **It is not per-calculation.** One destination per machine: set on a page
  that only opens with a calculation loaded, it would still change for every
  run on the box.
- **One card would hold two files**, kept apart only by a comment: the ticks
  go into the calculation's records, which travel; the address and key go into
  `config_dir()/secrets/notify`, which must not. A rule held by a comment is a
  rule waiting to be broken by the next edit.
- **Issuing a listener key needs a page** as well as `molbuilder
  notify-token`, so setting this up end to end never drops to a shell
  *(reported 2026-08-31 as "it seems the code is missing")*.

Task setup writes the calculation's two records — `task.json` and
`job-request.json`, the ticks and the channel names in the second
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.5) — and no
secret: there is no other file it can reach.

---

## 2. The one rule: this page writes secrets and never reads them back

> **A settings page that can show you a secret is a settings page that can
> leak one.**

So every response from every route here is built to be safe to look at:

| | what the page can show |
|---|---|
| a stored **key** | that it is *there*, never what it is |
| **any** address | **masked to host + last few characters** — enough to tell two apart, nowhere near enough to use |
| a **newly issued** key | once, at the moment it is issued, and never again |
| a refused save, a failed **Test** | the fault — the address rule's, or what failed — **never the address**, which an error's own text would quote (`run-reports.md` § 3) |

The masking rule is not caution for its own sake: *"an address, not a
secret"* is true of a listener's URL and false of a Slack webhook, whose
address is the credential and would be readable by anyone signed in to the
server.

**And it covers every address, not just a webhook's.** Masking only the kind
that needs it means asking *which kind is this*, and § 3's answer is the kind
ticked at the save — so a Slack URL saved under the listener's tick would be
classed a listener and printed whole. A rule mislabelling can defeat is not
a rule. A listener address loses nothing: the tail still names the segment, § 4
shows the route in full, and an address is proved by **testing** it, which is
better evidence than reading it.

Issuing a secret and displaying a stored one are different acts. Only the
second one can never happen: a key that is never shown at the moment it is made
cannot reach the machine it is for, which is why `notify-token` prints it too
(`run-reports.md` § 4.3).

---

## 3. Channels

A **channel** is a name the person chose and what it resolves to. The file is
`<config dir>/secrets/notify`, mode `0600`, and `run-reports.md` § 3 owns its
format. A file looser than `0600` is said on the file's line in the doctor's
own sentence, with its `chmod` (`placement.notify_channels_finding`,
[`configuration.md`](?doc=configuration.md) § 2.1b); a tighter one
is no finding.

Each row shows the name, the kind, the address under § 2's rule, and how the
last test went. The actions are **Add**, **Test**, **Remove**.

*Whether a key is stored* is not shown. The kind is the one ticked when the
channel was saved, else read from its address's host (`monitor.channel_kind`,
[`run-reports.md`](?doc=execution/run-reports.md) § 4.1b), and a key plays no
part in it: a listener added with no key is listed as a listener, and its
reports go unsigned (a later save with the box empty keeps a key stored, § 3).

**Two kinds, and the page asks which**, because the two are authorized
differently and a person cannot be expected to infer it from a URL:

- a **webhook** (Slack, Discord) — the address is the whole credential and
  there is no key;
- a **molbuilder listener** — a plain address plus a key that signs the body
  and never travels.

**A name typed that is a stored channel's ticks its kind**: a save
sends the kind ticked, so an edit of a listener's address under the form's
first kind would have saved it as a webhook — every report then unsigned, and
refused. Another kind can still be ticked after the name. The key is issued to
the name typed in *Issue to* (§ 4).

**Saving merges, twice over** (`run-reports.md` § 3.1). Saving one channel
leaves the others exactly as they were, and within a channel the fields this
page manages go over whatever is already stored — so the empty key box means
*unchanged*, and a `headers` block this page has no input for survives an edit
to the address. Removing a channel is **Remove**; it is never a side effect of
a save.

**One thing a save does clear**, and it is the previous format rather than
anything anyone put there: a single-destination file's top-level `url`, `key`
and `headers`. Once the file has a `channels` map those three are read by
nothing, so leaving them leaves a live credential in a file whose whole purpose
is holding one deliberately — and it would make this page's own message,
the monitor's (`monitor.channels_shape_problem`: *re-save it on the This
machine tab*), false. Keyed by name, not
by *"anything that is not `channels`"*, so the merge rule above still holds for
a field added later.

**An address is saved only if the monitor would send to it** — the monitor's
own rule (`run-reports.md` § 3, `monitor.address_refusal`): a web address with
no space or control character, `https://` — or `http://` for a molbuilder
listener on a host you trust — and `https://` only for Slack and Discord, whose
address is the credential. A refusal names the fault and never quotes the
address. A channel already in the file that fails the rule is listed, marked as
one the monitor skips, with its fault.

**Test is the part worth the most.** A channel is only known to work when a
report arrives, and this is the only check that exercises the file, the
address, the route segment, the signature, egress and TLS together. The result
is stored beside the channel so Task setup can show it — a name with no
evidence behind it is exactly the silent failure this whole area keeps
producing.

### 3.1 The file is written here, always

**Every config file molbuilder manages is saved on the machine molbuilder
runs on** *(user, 2026-09-01)*. There is no mode, no probe and no branch: this
page writes `<config dir>/secrets/notify` on this box.

The page writes the file whatever `launch.mode` says: that setting chooses
how a job starts on this machine
([`running-a-job.md`](?doc=execution/running-a-job.md) § 5.4), not where the
jobs run.

**The cross-machine case is real, and it is not this page's to solve.** A
bundle is prepared here and copied to the machine that runs it
([`preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)
§ 1), and the monitor beside the job reads its channels *there*. Getting a
secret to that machine is **the user's job, by design** — and the generated
run script assumes it happened, carrying **no cleartext secret**, because
embedding one would violate the security protocol.

**So the page tells rather than generates.** A disclosure names what the
script will look for and where:

| | |
|---|---|
| `<config dir>/secrets/notify` | the channels file, `0600`, same shape as here. A channel a job request ticks must exist there under the same name, or nothing is sent to it — the monitor log says which |
| `<config dir>` is | the config directory as [`configuration.md`](?doc=configuration.md) § 2.1c resolves it — the page spells out its three places — resolved **on that machine**, so it need not match this one's |

It emits no shell and holds no key. Running molbuilder on the target and using this page
is the simplest way to put the file in place — copying the file across works
too.

---

## 4. The listener

The other half. This
section shows whether this server is receiving run reports at all: the route
segment, who holds a key, and one action — **Issue a key**.

It is the same act as `molbuilder notify-token` and it writes the same file, so
`run-reports.md` § 4.3 and § 4.4 govern it unchanged. In particular:

- **the key file is the switch** — the listener is registered because that file
  exists and carries a route, not because a setting says so;
- **a second key joins the route already in the file**, so issuing one for a
  colleague cannot move the route out from under everybody;
- **rotation is an act, never a side effect.** `serve` reads these values and
  never mints them.

**Whose file is it?** `config_dir()` belongs to the OS account the server runs
as; a molbuilder login is a person. molbuilder does not manage that mapping and
does not try to — `access-control.md` § 8 rule 3 applied to the filesystem.

### 4.1 What arrived — the reports received

The listener appends and never reads (`run-reports.md` § 4); reading is a
signed-in browser's job, and this is where. Under the listener's state the tab
lists **every report this server keeps**, whoever's key sent it — each
person's file and the older ones rotated beside it (`<user>.jsonl.1` to `.5`,
`run-reports.md` § 4.1a) — newest first: the name its key was issued to, the
time it was sent, the calculation and its job, the machine it ran on and the
event, each opening to the **same card Slack and Discord got**, its summary
line among it (the one picture, `monitor.card`, in the page's own spelling: title,
headline, the field grid, the state's colour). The card is laid out for the
`web` receiver — the field order, whether the grid is three abreast — by the
layout file (`run-reports.md` § 4.1c). **The filter is the one narrowing** —
by calculation, machine, event or the name the key was issued to; the server
narrows nothing before it *(the user, 2026-12-05: "since you already have the
filter, why ... filter before the filter")*; while the tab is open the list follows
what arrives (a poll every 30 s);
and the header shows how many arrived since you last looked (a per-browser
convenience). Read through one door, `GET /api/notify/reports`, which reads
each file through the reports reader (`parse/instruments/reports.py`) — the
page parses nothing. A report is a measurement sent from elsewhere, not a
folder here: the tab links it to nothing.

### 4.2 Cleaning up — removing old reports

*(The user, 2026-12-05: "Can we have a clean up button to remove old
record?")* Under the reports, an admin ([`access-control.md`](?doc=ops/access-control.md)
§ 5) sees **Clean up**, beside a box of days, 30 to start. The first click
says how many reports were sent more than that many days ago — *"Click again
to remove 41 reports sent more than 30 days ago — they cannot be brought
back."* — and removes nothing; the second click removes them and says how many
went. **Anything else you do in between cancels it** — any other click or
typing on the tab *(the user, 2026-12-05: "Anything else")*. Every person's reports are among
them: the server keeps them all, and the list shows them all (§ 4.1). Once none
is left the list says *No reports kept.* Anyone who is not an admin sees no
button. A report the reader cannot read is kept — this is a clean-up by age,
not a judgement of a line.

**For developers.**

| step | where | what |
|---|---|---|
| who sees it | `GET /api/notify/reports` answers `can_clean` (`admin.is_admin_request`) | the page draws the box and the button only when it is true |
| the count | `POST /api/notify/reports/clean` with `{days, dry: true}` | `{ok, count}` — the reports whose time is before *now − days* (`sent_at`, else the listener's own `received_at`), counted by the same function that removes them; nothing written. A line is a report by the reader's one rule (`parse/instruments/reports.report_of`), so the count is of what the list shows |
| the removal | the same route with `{days}` | `{ok, removed}`; a non-admin is refused with the one 403 (`admin.not_an_admin`); `days` a whole number, 0 or more — 0 removes every report |
| the files | `notify.remove_reports_before(cutoff, dry)` | each file `notify.reports_files` names — every person's and the older ones rotated beside it — rewritten in place, keeping every line not older than the cutoff and every line that does not read; a rotated file left with nothing is deleted, a person's own file emptied and kept, since the listener writes to it. Every file is rewritten **holding its person's writer's lock** (the rotating handler `notify._logger_for` keeps, made if no report has come since the server started), so a report arriving meanwhile waits and lands after, never lost to the rewrite; the writer's file stays open in append mode, so it writes at the new end |
| the page | `this-machine/page.js`, `cleanReports` | a control that arms on its first click and acts on its second ([`ui-contract.md`](?doc=web/ui-contract.md) § 11), as a channel's **Remove**: the first click asks the count and arms for those days — a count of none arms nothing — the second removes, then the list is read again. **Anything else disarms it** (`disarmClean`): any other click or typing on the tab — a click and an input listener on the document, in the capture phase, so they see it before the control acts — a channel's save or a key issued by the keyboard, and a refusal; and the clean-up disarms a channel's pending Remove, its sentence with it. A count answered after the days were changed is dropped |

---

## 5. What this tab does not do

- **It does not read a calculation** and does not care whether one is open.
  Nothing here is scoped to a project.
- **It does not decide anything about a run.** A channel is where a message
  goes; the monitor's boundary (`run-reports.md` § 5) is unchanged — it
  observes and notifies, and never mutates the calculation.
- **It does not manage people.** There is no user list, no roles, and no
  mapping between a molbuilder login and an OS account.
