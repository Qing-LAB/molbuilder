# Access control — who reaches this server, and what they may do

**Role:** contract
**Domain:** ops
**Companions:** [`ops/deployment.md`](?doc=ops/deployment.md) (how the server is
started, bound and exposed — the operational half of everything below; its
§ 4, *Restarting the server from the browser*, says why the restart mechanism
has the shape it has); [`ops/installation.md`](?doc=ops/installation.md) (the env
model); [`web/web-api.md`](?doc=web/web-api.md) (the
routes these gates sit in front of); [`design.md`](?doc=design.md) (the
project-wide stance this is an instance of).

`molbuilder serve` starts a server that reads and writes a real `projects/`
tree. On a laptop that is one person's own files. On a group machine it is
several people's, over a network, with calculations running.

**This document is the design of the gates between those two situations** —
what each one asks, why each is its own and not one, what happens when a
gate is misconfigured, and which parts are known to be wrong today. It is not a
setup guide: how to *turn on* sign-in through an identity provider (single
sign-on, **SSO**: Google, or a CAS server such as ASU's) or *tune* the limiter
is [`ops/deployment.md`](?doc=ops/deployment.md) § 3 and § 4.

> **Words used in this document.** The project's shared words are
> [`README.md`](?doc=README.md), *Words this repository uses in a specific
> way*, and the science terms [`science/overview.md`](?doc=science/overview.md)
> § 8; these are this page's own.
>
> - **A session** — the signed cookie a browser gets after signing in. It holds
>   one thing that matters here: `user.email`, as its email key — trimmed and
>   casefolded (`runtime_config.email_key`).
> - **The auth gate** — the check that runs before every request and answers
>   *do I know who this is*.
> - **The limiter** — the per-IP check that answers *does this traffic look like
>   somebody probing for a way in*. It judges **behaviour**, never identity.
> - **An admin** — a session whose email is in a named list. Not a role, not a
>   permission system: one list, read by four subsystems.
> - **The supervisor** — the parent process that can start a fresh server.
>   Present by default; absent under `--no-supervise` or `--debug`.
> - **Allowlisted** — an IP the limiter never counts against (loopback, by
>   default). Different from *authenticated*, which also skips the limiter, for
>   a different reason.
> - **Blocked** — an IP the limiter is refusing, with an empty `429` and
>   `Connection: close`, for the cooldown (1 hour by default).

---

## 1. The goal

**A lab tool you can put on a network without it becoming a liability — where
the state you get by configuring nothing is the safe one.**

Every gate below is arranged so that a mistake makes a capability **missing**,
never **universal**. A forgotten config line loses you a button; it never hands
a stranger your files.

### 1.1 What that looks like in use

Four situations, and what each one meets:

**One person, one laptop.** `molbuilder serve foreground`, no config. No sign-in: there is
nobody to distinguish from. The bind guard (the server refuses a non-loopback
address without TLS unless told otherwise,
[`ops/deployment.md`](?doc=ops/deployment.md) § 1.1) keeps it on loopback, so
"no auth" is true and safe at once. The limiter is running, and loopback is allowlisted, so
it never fires. Nothing to set up, nothing to get wrong.

**A group machine.** An `auth` section names one or more identity providers, and
the server binds a real interface behind TLS. Everyone signs in with the account
they already have; molbuilder learns an email address and nothing else. The
limiter is now doing real work, because the port is reachable by strangers.

**Somebody probing.** A scanner walks `/admin.php`, `/.env`, `/wp-login.php`,
then tries `?q=<script>`. The first pattern that is unambiguously an attack
blocks the IP immediately; short of that, twenty 4xx in thirty seconds does. The
block is an empty `429` with the connection closed — cheap for the server, and
it tells the scanner nothing about what is behind it.

**A developer who just changed the code.** They press **Reload server**, and a
fresh interpreter comes up with the new Python. The button exists only under
a supervisor, and only for an admin — anyone who can sign in, unless the
`admin` section names addresses (§ 5, § 6).

---

## 2. Seven questions, seven gates

They are separate because they are different questions, and one answer would be
wrong for at least one of them.

| The question | What answers it | What it does when the answer is no | Where |
|---|---|---|---|
| **Do I know who this is?** | the auth gate (SSO) | browser → `/login`; `/api/*` → `401` JSON | `web/auth.py` |
| **Does this traffic look hostile?** | the rate limiter | empty `429`, `Connection: close`, 1 h | `web/rate_limit.py` |
| **May this person read and clear the block list?** | the `admin` list | `403` | `web/admin.py` |
| **May this person stop the process everyone shares?** | supervisor **and** the `admin` list | `404` with no supervisor — the route **does not exist** — and `403` with one | `web/app.py` |
| **May this person run arbitrary code on this machine?** | supervisor **and** the `admin` list — *or*, on a server with no sign-in, loopback asked by a loopback name | `404` unless a `serve start` supervisor holds this port (under `serve foreground` or `--no-supervise` there is none to ask), `403` with one | `web/admin.py` (`refuse_running_code`), for the notebook and the Jobs tab (§ 2.0) |
| **May this person remove old run reports?** | the `admin` list | `403` | `web/blueprints/notify_setup.py` ([`web/this-machine.md`](?doc=web/this-machine.md) § 4.2) |
| **May this program write a run report?** | the listener's signature over the exact body — the route registered only where `notify_keys` names a route and holds keys; it takes no session (§ 3.2) | a plain `404`, whatever failed | `web/blueprints/notify.py` ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 4.1) |

Read rows three to six together: **one list answers all of them**, and they
refuse in two ways — a 403 for the block list and the reports' clean-up, and
404-then-403 for the restart, the notebook and the Jobs tab: nothing there with no supervisor to ask, a refusal
with one. § 5 and § 6 are why.

### 2.0 The fifth gate — a live kernel

`POST /api/jupyter/start`, `/stop`, and the notebook itself, passed through at
`/jupyter/…`, hand out arbitrary code execution as the account running the
server. That is the capability `POST /api/admin/reload` guards, arrived at from
the other direction, so who may use them is this page's rule.

Three things make it differ from the restart gate, and each is deliberate:

1. **The routes are always registered and refuse per request.** The restart
   route is absent when it cannot work; these answer **404** when there is no
   supervisor to ask, because the precondition — a live supervisor holding a
   notebook — is a *request-time* fact, and gating registration on an
   environment variable made the URL map depend on how the process was
   started. Same thing a client sees; decided when it is knowable.
2. **403, not 404, for a caller who may not press it.** There is a button to
   refuse, so the honest answer is *not yours*, not *does not exist*.
3. **ONE EXCEPTION, deliberately narrow: loopback on a server with no sign-in
   configured.** On such a server the `admin` list can never answer yes — it
   needs a session and none can exist — so the capability would be unreachable
   from the browser on every developer's own machine, which is where notebooks
   are used. It is not a hole: a client on the loopback interface already has a
   shell on this account and can run `molbuilder jupyter start` directly, and
   with no sign-in every file endpoint is open to it anyway. It requires BOTH
   conditions: a server *with* sign-in falls to the `admin` list even on
   loopback, and a server without sign-in gives nobody off-machine the button —
   which matters, because "no providers" does not force a loopback bind.
   **And the peer alone is not enough: the page must have been asked for by a
   loopback name** (`localhost`, `127.0.0.1`, `::1` — the browser's own `Host`,
   `serve_daemon.is_loopback`). A web page from anywhere whose name its owner
   points at `127.0.0.1` is fetched by the browser on this machine, so it
   arrives from loopback too; the name it was asked by is that page's own, and
   is what refuses it.
   **Except through a reverse proxy on this machine**, which makes every
   visitor a loopback caller asking by the name the proxy forwards: an
   unauthenticated molbuilder behind one hands the notebook — and every file —
   to everyone the proxy lets through. Behind a proxy, turn sign-in on
   ([`ops/deployment.md`](?doc=ops/deployment.md) § 3) *(the user, 2026-11-15)*.

**And reaching the notebook is the same capability.** Using a running kernel is
the same code execution as starting one, so the `/jupyter/…` pass-through asks
this gate on every request before anything reaches Jupyter — refusing another
page's request (`Origin`) as well as another person — and presents the
notebook's token itself; molbuilder never hands it to the browser. `GET
/api/jupyter/status` withholds the paths of the open notebooks from any
caller who may not control it, by never producing them. [`web/jupyter.md`](?doc=web/jupyter.md)
§ 5.1 is the payload contract; § 2 and § 6 there are the pass-through and how
the gate is built (`admin.may_run_code`, `admin.refuse_running_code`).

**And the Jobs tab is the same capability** *(the person, 2026-12-27: "yes,
allow cancelling any of my queue jobs")*. Launching a calculation here runs an
engine as the account serving the page, and stopping or cancelling a job acts
on that account's processes and its queue; the tab's other acts — a job's
messages, forgetting one — and its list are about the same jobs, molbuilder's
or not, and the folders they run in. So every route of the Jobs tab asks this
gate, whole — the same `admin.refuse_running_code`, never a second one
([`web/tabs.md`](?doc=web/tabs.md) § 4a; its routes
[`web/web-api.md`](?doc=web/web-api.md) § 4, *Jobs*). The gate's sentences name
no notebook, so each condition reads the same on every route it guards.

### 2.1 A request, walking through them

Flask runs its before-request hooks in the order they were registered, and
**auth is registered before the limiter**. That order is not a detail — it is
why a hostile string aimed at a real page is refused but never *blocked* (§ 7):

```mermaid
flowchart TB
    R(["a request arrives"])
    A{"do I know<br/>who this is?"}
    LOGIN["browser → /login<br/>/api/* → 401 JSON"]
    SKIP["the gate marks its own 401<br/>so the limiter does not count it"]
    L{"does this traffic<br/>look hostile?"}
    B["empty 429 · Connection: close<br/>cooled off for 1 hour"]
    ADM{"an admin-only route?"}
    SUP{"the restart, the notebook or the Jobs tab:<br/>a supervisor to ask?"}
    NB{"the notebook or the Jobs tab, on a server<br/>with no sign-in, asked on<br/>loopback by a loopback name?"}
    LIST{"on the admin list?"}
    A403["403 — not an admin"]
    A404["404 — no supervisor: the restart route<br/><b>does not exist</b>;<br/>the notebook's and the Jobs tab's answer 404"]
    OK(["served"])

    R --> A
    A -->|"no session, and auth is on"| LOGIN --> SKIP
    A -->|"known, or auth is off,<br/>or a public endpoint (§ 3.2)"| L
    L -->|"hostile"| B
    L -->|"fine, or allowlisted,<br/>or authenticated"| ADM
    ADM -->|"no"| OK
    ADM -->|"the block list or<br/>the reports' clean-up"| LIST
    ADM -->|"the restart, the notebook<br/>or the Jobs tab"| SUP
    SUP -->|"no"| A404
    SUP -->|"yes"| NB
    NB -->|"yes — the one exception (§ 2.0)"| OK
    NB -->|"no"| LIST
    LIST -->|"yes"| OK
    LIST -->|"no"| A403
```

**Two boxes skip the limiter for two different reasons, and the difference
matters.** *Allowlisted* means an address the limiter never counts — loopback,
by default. *Authenticated* means the limiter has no reason to judge you,
because you already answered the first question. Mixing them up is how the
1-hour block ends up applied to somebody who signed in correctly.

---

## 3. Identity — outsourced, and optional

### 3.1 molbuilder never holds a password

There are no accounts and no password store. When an `auth` section is present,
identity is verified by a provider you already trust — Google, GitHub, Microsoft
/ Azure AD, ORCID (OAuth 2.0 / OIDC), or Apereo CAS — and molbuilder receives a
yes/no plus a verified email. That is deliberately the whole of it: the most
dangerous thing a small tool can own is a password database, so it owns none.

The flow, from `auth.py`:

1. A visitor with no session asks for any page.
2. They are sent to `/login`, which shows one button per configured provider.
3. The provider runs its own sign-in — including any institutional federation
   behind it, which molbuilder never sees.
4. It returns to `/oauth-callback/<id>` or `/cas-callback/<id>`.
5. molbuilder extracts the email and checks it against **that provider's own**
   `allowed_users` list.
6. On success a signed session cookie is set and the user lands on the page they
   originally asked for.

**`allowed_users` is per provider, not global.** "Anyone with a Google account"
and "anyone in our CAS realm" are different populations, and one flat list would
force the looser one on both.

### 3.2 What answers without a session

A short, deliberate list — everything else goes through the gate:

`/login`, `/login/<provider>`, the two callbacks, `/logout`, `/api/health`
(liveness probes must not need a session), `static` (the browser fetches CSS and
JS before any session exists), the vendored Plotly bundle — and the run-report
listener (`notify.api_notify`), registered only where its key file carries a
route: a monitor on a compute node cannot sign in, so it takes no session and
checks a signature over the exact body instead
([`execution/run-reports.md`](?doc=execution/run-reports.md) § 4.1).

Adding an endpoint to that list makes it public. It is a decision, not a
convenience.

### 3.3 A browser and a program are refused differently

Same gate, two answers, because the callers cannot use the same one. A browser
gets a redirect to `/login` with the path it wanted stashed, so signing in
returns it there. Anything under `/api/` gets a clean JSON `401` carrying a
`login_url` — a JavaScript client can render *please sign in* instead of trying
to parse a login page as data. The pages do, in one place: the one reader of
an answer ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12) says *signed
out* once, its **Sign in** link the page itself in a new tab — the browser
road above, which returns there — so the tab that asked keeps what it holds.

### 3.4 The session key lives outside the repo

Sessions are signed with a key at `<config dir>/secrets/secret_key` — one home,
not a configured path ([`configuration.md`](?doc=configuration.md) § 2.1e;
`<config dir>` is [`configuration.md`](?doc=configuration.md) § 2.1c's).
Not in `molbuilder.json`, not in the
tree, and never committed. Client secrets follow the same rule: one file per
provider kind, `<config dir>/secrets/<kind>_client_secret`. See
[`ops/deployment.md`](?doc=ops/deployment.md) § 5.1.

**And so does the config that names them.** `molbuilder auth-setup` writes the
file the server reads, `<config dir>/molbuilder.json`
([`configuration.md`](?doc=configuration.md) § 2.1c), asked of the reader's own
resolver. So
the wizard can never report success into a file nothing consults, and its
config and its secrets land in one directory. A `./molbuilder.json` is neither
read nor written ([`configuration.md`](?doc=configuration.md) § 2.1a).

> **The file is gitignored, and has never been committed** —
> `molbuilder.json`, which holds `auth` and `tls`.

---

## 4. Hostility — the limiter judges behaviour

On by default (`rate_limit.enabled: false` switches it off), per IP, in process. It exists for one caller: **somebody enumerating
paths to find a weak point.** Everything about its shape follows from that.

### 4.1 The three signals

| Signal | Trips on | Default |
|---|---|---|
| **Attack signature** | one match in the decoded path+query — cross-site scripting (`<script`, `<meta http-equiv`, `document.cookie`), SQL injection (`union select`, `; drop table`), path traversal (`/etc/passwd`, `../../../`) | on whenever the limiter is: a threshold of 0 does not turn it off |
| **404 storm** | `threshold_404` or more 4xx responses within `window_404_s` — a scanner walking for files | on — its numbers are [`ops/deployment.md`](?doc=ops/deployment.md) § 4's |
| **Total burst** | `threshold_total` requests within `window_total_s` | **off** (`0`) |

The path is URL-decoded *and* `+`-unpadded before matching, so encoding
`%3Cscript%3E` does not walk past the signature check.

A trip blocks the IP for `cooldown_s` ([`ops/deployment.md`](?doc=ops/deployment.md) § 4 gives its default), answering an empty `429` with
`Retry-After` and `Connection: close`. No body, no page render, no hint about
what is behind the door.

### 4.2 Two ways to never be counted, for two different reasons

- **Allowlisted IPs** (loopback by default). With nothing in front of the
  server, a loopback request really is local. Behind a reverse proxy on the
  same host every request arrives from loopback, so unless the server is told a
  proxy is in front, the limiter never counts anyone. *Is a proxy in front?* is
  answered by two keys, and they trust different things:
  - `auth.trust_proxy` installs werkzeug's `ProxyFix` for one hop, so sign-in
    builds the public URL, and every address the server reads — the limiter's
    included — becomes the one the proxy added. It exists only beside
    `auth.providers`: it cannot be set without sign-in.
  - `rate_limit.trust_proxy` makes the limiter alone take the **first**
    `X-Forwarded-For` entry — the one a visitor can write when the proxy
    appends to the header.

  With the first on, the second adds only that forgeable reading; and a server
  with no sign-in behind a proxy can set only the second, so the forgeable
  reading is all it has. Either key trusts exactly one proxy, which must drop
  what a client sends in those headers. How to set one up:
  [`ops/deployment.md`](?doc=ops/deployment.md) § 2.
- **A logged-in session.** Somebody who came through the sign-in gate has already
  been vouched for by an identity provider; the limiter is there to deflect
  anonymous probing, not to throttle a colleague who is mis-clicking.

### 4.3 Only 4xx counts, and that is what makes the front end cheap

`record_response` discards anything that is not `400 ≤ status < 500` before it
reaches a buffer. A 200 or a 304 is invisible to the limiter.

That is not an implementation detail — it is the assumption that lets every
static asset revalidate on every page load ([`ops/deployment.md`](?doc=ops/deployment.md)
§ 4, *Restarting the server from the browser*). ~170 assets asking
"is my copy still good" answer 304, and 304 does not count. If the limiter is
ever widened to count 3xx, ordinary use trips it; `tests/test_rate_limit.py`'s
`test_200s_do_not_count_toward_storm` pins the predicate for 200s.

### 4.4 Why total-burst ships disabled

Total-burst counts **successes**, and the Results tab polls system load once a
second, so a 60-per-60 s ceiling blocks a legitimate open tab within the minute.
Counting successes toward an abuse signal punishes the traffic the tool exists
to serve. The 404-storm signal already catches the canonical scanner, which
generates 4xx and not 2xx. A paranoid deployment can switch it on; the
recommended floor is 600 (10/s sustained), well above any poll cadence.

---

## 5. Admin — one list, one meaning

**Who may do the things only an operator should do** lives in its own section:

```json
"admin": { "emails": ["operator@asu.edu"] }
```

Four subsystems ask it — who may read and clear the rate limiter's block list
(`GET /api/admin/rate_limit/status`, `POST …/clear`), who may restart the
server (§ 6), who may start the notebook and use the Jobs tab (§ 2.0), and who may remove old run
reports (`POST /api/notify/reports/clean`,
[`web/this-machine.md`](?doc=web/this-machine.md) § 4.2) — and they get the
same answer.

**Absent or empty means ANYONE WHO CAN SIGN IN** — and that is not an open door,
because the door was already locked upstream. `auth.providers[].allowed_users` is
a **required** field, so a session exists only for someone an operator wrote down
by hand. There is no configuration in which "anyone who signed in" reaches the
public: write no auth config and there is no login at all; write one and you have
named every person yourself.

**Naming addresses here NARROWS it.** With the section present, only those
addresses are admins and everyone else who can sign in is not — which is the
setting for a shared deployment where signing in and operating the process are
different privileges.

**Why the default is not the other way round.** A second list that repeats the
allow-list is two lists to keep in step for one question, and on a
single-operator server it is the same address written twice. The failure is
silent: the capability is simply missing, which looks like a broken build rather
than a policy. The safety here comes from the required allow-list, not from
asking an operator to name themselves again.

**What that costs on a laptop: nothing.** Loopback is never rate-limited, so
there is no block list to clear; and with no sign-in there is no Reload button
at all, since it needs a session and a supervisor (`molbuilder serve restart`
from a shell does the same).

> **`rate_limit.admin_emails` is refused by name**, pointing at the `admin`
> section. One list answers every question, and it is installed apart from the
> limiter, so turning the limiter off never changes who is an admin.

## 6. Stopping the process — absent without a supervisor, refused to a non-admin

**Reload server** exits the process with a sentinel its supervisor is waiting
for, so a fresh child starts with every Python module imported again. The design
of that mechanism is [`ops/deployment.md`](?doc=ops/deployment.md) § 4,
*Restarting the server from the browser*; what belongs here is who may press
it.

`POST /api/admin/reload` **is registered only when a supervisor is running**:
`serve start` always runs one, and `serve foreground` does unless
`--no-supervise` or `--debug` takes it away. Without one nothing brings the server back, and an endpoint that
stops an unsupervised server leaves a dead site with no way back from a browser —
so without one the route does not exist: **404**, and the button is missing,
which is what it is. Whether a supervisor runs is a property of the deployment,
not of who is asking, so it decides whether the route **exists**; who is asking
decides what it **answers**.

**With one, it answers an admin, by § 5's rule** — the one the block list asks:
anyone who can sign in, unless the `admin` section names addresses, which
narrows it. Anyone else gets **403**, in the one sentence `web/admin.py` owns,
and anonymous is never an admin.

Two smaller decisions follow the same grain:

- **The button is drawn hidden and revealed**, after
  `GET /api/admin/reload/available` says this session may use it. A control that
  appears and then vanishes reads as a permission being taken away, and a
  session the `admin` section leaves out never sees this one.
- **The confirm names the cost out loud**: everyone using the server is
  disconnected, and saves still in flight are lost — `persist` does not wait for
  the server ([`web/workspace.md`](?doc=web/workspace.md) § 6), so *sent* is not
  *saved*.

---

## 7. Where the gates touch, and where they rub

Five honest sharp edges. Each is stated because finding one by surprise is worse
than reading it here.

**⚠ TLS is not authentication.** The bind guard checks *host + TLS* and never
asks whether auth is on — and auth is opt-in: with no `auth` section in
`molbuilder.json` the server authenticates nobody. So
`molbuilder serve start --host 0.0.0.0 --cert … --key …` passes the guard while
serving a **public, unauthenticated, fully read/write/delete `projects/` tree**.
Encryption on the wire is not access control: `--cert`/`--key` alone is defence
in depth. A real deployment turns auth on (§ 3) or sits behind a proxy that
authenticates ([`ops/deployment.md`](?doc=ops/deployment.md) § 2).

**⚠ The app can generate 4xx during ordinary use, and the limiter counts 4xx.**
So the rule is: **a 4xx means the request was wrong, not that the answer was
empty.** Asking the workspace "did I leave anything here?" answers `200` with an
empty result, so a tab restoring its own state never counts against its user;
the auth gate's own answer is the other case, below.

**The sign-in check is not evidence.** The auth gate's *"I do not know who you
are yet"* is a 4xx. A session expiring with a tab open would turn the page's
once-a-second poll into twenty 4xx in thirty seconds, an hour's block on every
path, the sign-in page included. So the gate marks its own answer and the
limiter skips it. Not "ignore 401
everywhere": a 401 from somewhere else has a different author and may mean
something. Everything else is untouched — pinned by three tests: the polling tab
is never blocked, a scanner walking for files still is, and an attack string is
still blocked on sight.

**⚠ The attack-signature check does not run on a path that maps to a real page,
when auth is on.** Flask runs before-request hooks in registration order, and
auth is installed before the limiter — so for `/?q=<script>` the sign-in
redirect answers first and the limiter never looks. The request is not served
either way, so nothing leaks; what is lost is the **block**, so that visitor is
never cooled off. A scanner is unaffected in practice, because it probes paths
that map to nothing and those reach the limiter untouched. Pinned as a known
shape in `tests/test_rate_limit.py` rather than left to be rediscovered.

**The admin API needs auth on.** With no `auth` section (or under `--no-auth`)
there is no session, so `is_admin_request()` is false for everyone: both block-list routes answer `403`
forever, and so does the restart route, whose button is never drawn. On the default localhost shape that costs nothing — loopback is
allowlisted and can never be blocked, so there is nothing to clear. If you want
to *use* the admin API, turn auth on.

**Everything here is per process.** Block state is in memory: it clears on
restart — including a restart the Reload button caused — and two workers would
keep two independent block lists. It is one more reason `serve` is one process
and production means a proxy in front, not a worker pool
([`ops/deployment.md`](?doc=ops/deployment.md) § 2).

---

## 8. The rules underneath

The transferable part. A new gate should be able to point at one of these.

1. **The safe state is the one you get by doing nothing.** Every default here is
   the restrictive reading, and every misconfiguration removes a capability
   rather than granting one. The admin list's empty default — anyone who can
   sign in — keeps the rule: a session exists only for someone an operator
   named in the required allow-list (§ 5).
2. **Absent beats refused, when existence is itself the answer.** A capability
   that cannot be exercised safely should not appear. `404` is not rudeness; it
   is the honest statement that there is nothing there. **A refusal that looks
   different from absence gives away the thing absence was hiding**: if a wrong
   credential answers `401` where an unconfigured server answers `404`, the
   refusal has confirmed the capability is switched on. A gate built on this
   rule answers both the same way.
3. **Identity is borrowed, never stored.** No accounts, no passwords, no reset
   flows. molbuilder learns an email from somebody whose job this is.
4. **Judge behaviour, not people.** The limiter never asks who you are, only
   what your traffic looks like — which is why a signed-in user skips it and an
   anonymous scanner does not.
5. **One question, one gate.** A check for each question, never one for two.
   Merging them is how "may read the block list" quietly becomes "may stop the
   server" — see § 5.
6. **Name the cost of a destructive action before doing it, in the user's own
   terms.** Not "confirm?", but *everyone is disconnected and unsaved work is
   lost*.
7. **Prefer the secret that never travels.** A bearer token proves *I know the
   secret* by sending it, so every request is one more chance to capture a
   credential that works forever and on any body. A signature over the request
   body proves the same thing while the secret stays on the machine holding it,
   and what does travel is valid for one body only. Obscurity — an unguessable
   path, a quiet name — is a worthwhile layer on top of that and never a
   substitute for it. Obscurity committed to a public repository is not
   obscurity, so anything meant to be hard to guess is **generated per
   deployment**, not chosen once and shipped.
8. **A secret that must reach a second machine is minted only by an explicit
   act.** `serve` may generate a secret that lives here and nowhere else — the
   session key does exactly that on its first run with sign-in configured (§ 3.4), and rotating it only asks
   people to sign in again. It may never generate one whose counterpart is held
   by another machine, because nothing here can deliver the replacement: the far
   side keeps presenting the old secret, is refused, and **the failure looks
   like silence rather than an error**. Creating those belongs to a command a
   person runs on purpose.

---

## 9. How it is verified

The gates' tests. The server's own — TLS, the bind guard, the supervisor, the
headers every response carries — are [`ops/deployment.md`](?doc=ops/deployment.md)
§ 7's map.

| What | Where |
|---|---|
| The limiter, signal by signal — signature · 404-storm · total-burst · TTL expiry · allowlist · `X-Forwarded-For` trust · the admin routes · the admin role gate · the sign-in check not counted · the authenticated bypass · disabled mode · LRU eviction | `tests/test_rate_limit.py` (12 classes) |
| Auth config validation + provider entries; the session cookie's security flags | `tests/test_auth_config.py`, `tests/test_auth_setup.py` |
| `--no-auth` refused off loopback | `tests/test_cli.py::test_serve_no_auth_refuses_non_loopback_host` |
| The reload gate — **404** with no supervisor, **403** for a session that is not an admin's; the availability answer in four configurations | `tests/test_admin_reload.py` |
| Successes staying invisible to the limiter (the § 4.3 assumption) | `tests/test_rate_limit.py::TestStorm404::test_200s_do_not_count_toward_storm` |

---

## 10. What this is not

- **Not a permission system.** There are two levels — signed in, and named in
  one list. No roles, no per-project ownership, no sharing model. Everyone who
  can sign in can read and write the whole `projects/` tree.
- **Not a defence against a determined attacker with a valid account.** The
  limiter deflects anonymous probing; the auth gate checks an email against a
  list. Neither contains somebody you let in.
- **Not multi-tenancy.** One `projects/` root, one workspace tree, one process.
  Separating two groups means two servers.
- **Not a production hardening guide.** The exposure shape — proxy, TLS
  termination, firewall — is [`ops/deployment.md`](?doc=ops/deployment.md) § 2.
