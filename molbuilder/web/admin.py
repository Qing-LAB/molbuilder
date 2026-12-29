"""Who may do the things only an operator should do.

MODULE: admin identity  (web/admin.py).  Contract: docs/ops/access-control.md § 5,
  and § 2.0 for the gate on running code (`refuse_running_code`).
  Callers: web/app.py (installs it; gates the reload route),
           web/rate_limit.py (the block-list routes),
           web/blueprints/jupyter.py (the notebook's start, and the gate),
           web/blueprints/jobs.py (the gate, on every Jobs tab route),
           web/blueprints/notify_setup.py (the run reports' clean-up).

ONE LIST, ONE MEANING.  Four subsystems ask this question -- who may read and
clear the rate limiter's block list, who may restart the server everyone is
using, who may start the notebook and use the Jobs tab, and who may remove old
run reports -- and they get the same answer.

**BY DEFAULT, ANYONE WHO CAN SIGN IN AT ALL.**  Not because the door is open, but
because it was already locked upstream: ``auth.providers[].allowed_users`` is a
REQUIRED field (runtime_config.py), so nobody reaches a session without being
named there.  A second list repeating those same names would be two lists to keep
in step for one question -- and on a single-operator server it is the SAME name,
written twice, with the button silently missing until you notice you owe the file
a second copy of yourself.

    "admin": { "emails": ["operator@asu.edu"] }      in molbuilder.json

Naming anyone here NARROWS it: with the section present, only those addresses are
admins, and everyone else who can sign in is not.  That is the setting to reach
for on a shared deployment where signing in and operating the process are
different privileges.

WHAT MAKES THIS SAFE is the required allow-list, not a second list here.  There is
no configuration in which "anyone who can sign in" means the public: an operator
who writes no auth config has no login at all, and one who writes it has had to
name every person by hand.

WHAT THIS COSTS ON A LAPTOP: nothing.  Loopback is never rate-limited, so there
is no block list to clear, and the restart button needs a supervisor before it
exists at all.
"""
from __future__ import annotations

from typing import Iterable

from flask import current_app, session
from .blueprints._shared import err


#: Where the resolved set hangs on the app.  Per-app, not module-global: tests
#: build several apps in one process, and a module-global would leak one app's
#: admins into the next one's requests.
_EXT_KEY = "molbuilder_admin_emails"


def install_admins(app, emails: Iterable[str]) -> frozenset:
    """Hang the admin set on the app, once, at setup -- as
    `runtime_config.get_admin_emails` resolved it (each by its email key,
    `runtime_config.email_key`, blanks dropped: the rule's one home)."""
    resolved = frozenset(emails or ())
    app.extensions[_EXT_KEY] = resolved
    return resolved


def named_admins(app=None) -> frozenset:
    """The configured set, or empty when nobody was named.

    Empty is the honest answer for "no `admin` section", "an empty list", and
    "this app never installed one" alike -- all three mean nobody is NAMED,
    which :func:`is_admin_request` reads as anyone who signed in.
    """
    target = app if app is not None else current_app
    try:
        return target.extensions.get(_EXT_KEY) or frozenset()
    except Exception:  # noqa: BLE001 -- outside an app context
        return frozenset()


#: What a request that is not an admin's is told.  ONE sentence for every
#: route that answers with it -- the restart, the rate limiter's block list
#: and the run reports' clean-up.
NOT_AN_ADMIN = ("admin auth required: sign in first -- or, if an `admin` "
                "section in molbuilder.json names specific addresses, sign "
                "in as one of them")


def not_an_admin():
    """The 403 every operator-only route answers a non-admin with."""
    return err(NOT_AN_ADMIN, 403)


def is_admin_request() -> bool:
    """True iff the session making this request may operate the server.

    ANONYMOUS IS NEVER AN ADMIN.  No session, no email: not an admin, whatever
    the config says.  That is the one rule with no exception.

    NAMED NOBODY MEANS ANYONE WHO SIGNED IN.  Reaching a session at all required
    being listed in a provider's ``allowed_users``, which is a required field --
    so this is not an open door, it is the door that was already locked upstream.
    Asking an operator to write their own address a second time, in a different
    section, to get a button on their own server is bookkeeping rather than
    safety.

    NAMED SOMEBODY NARROWS IT to those addresses.  On a deployment where signing
    in and operating the process are different privileges, that is the setting.

    The auth layer stores ``session["user"] = {"email": …}`` by its email
    key (`runtime_config.email_key`), so membership is case-stable.
    """
    try:
        user = session.get("user") or {}
    except Exception:  # noqa: BLE001
        # Outside a request context, or no session backend (no secret key).
        # Both mean "we cannot tell who this is", which is not an admin.
        return False
    if not isinstance(user, dict):
        return False
    from molbuilder.runtime_config import email_key
    email = email_key(user.get("email"))
    if not email:
        return False
    admins = named_admins()
    return (email in admins) if admins else True


# --------------------------------------------------------------------- #
#  The gate on running code on this machine (`access-control.md` § 2.0)  #
# --------------------------------------------------------------------- #

def is_supervised() -> bool:
    """Is there a supervisor that can actually be ASKED -- the one a
    notebook is held by, and the gate on running code asks for first?

    `SUPERVISED_ENV` alone is the wrong question.  `reload_protocol`'s own
    docstring says what that flag means --
    *somebody can respawn me* -- and TWO supervisors set it: `serve start`'s
    `serve_daemon.supervise`, which writes a pidfile and installs the two USR
    handlers, and `serve foreground`'s `cli._supervise_forever`, which does
    neither.

    So the probe is the thing the Start button actually depends on: a serve
    pidfile naming a live serve of ours, which is exactly what
    `signal_supervisor` will go looking for.
    """
    import os
    from ..reload_protocol import SUPERVISED_ENV
    if os.environ.get(SUPERVISED_ENV) != "1":
        return False
    from ..serve_daemon import pid_state, read_pid
    from .app import serve_port
    return pid_state(read_pid(serve_port())) == "ours"


def may_run_code() -> bool:
    """May THIS request run code on this machine -- start and stop the
    notebook, reach it, or ask any route of the Jobs tab: its list, a job's
    acts and its log, a launch (`access-control.md` § 2.0)?

    Two ways to yes, and the second is not a loosening of the first.

    1. **The `admin` list says so** -- the rule `POST /api/admin/reload`
       follows, and the one that applies whenever this server has sign-in.
       Running code on the machine everyone shares is the privilege
       `access-control.md` § 5 separates from merely being signed in.

    2. **There is NO sign-in configured and the request came from this
       machine.**  On such a server the admin list can never answer yes --
       `is_admin_request` requires a session and no session can exist -- so
       the capability would be unreachable from the browser on every
       developer's own machine, which is where notebooks are actually used.
       It is not a hole: a client on the loopback interface has a shell on
       this account already and can run `molbuilder jupyter start` (or
       anything else) directly, so the button grants nothing it did not
       have.  And with no sign-in configured every file endpoint is open to
       that same client regardless.

    The second way is deliberately narrow: it requires BOTH conditions.  A
    server with sign-in falls to rule 1 even on loopback, and a server
    without sign-in gives nobody off-machine the button -- which matters
    because "no providers" does NOT force a loopback bind (only the explicit
    `--no-auth` flag does), so an unauthenticated molbuilder can legitimately
    be listening on a network interface.

    ``request.remote_addr`` is the socket peer, so no header can forge it.
    `auth.trust_proxy` DOES install a ProxyFix (`web/auth.py`); it holds
    here by the condition rule 2 already requires: ProxyFix is installed by
    `init_auth`,
    which only runs when providers are configured, and rule 2 only runs when
    there are NONE.  So the two cannot coexist -- but the reason is the
    condition, not the absence of the middleware
    (`web/jupyter.md`).

    The one deployment this misreads is a reverse proxy on the same host in
    front of an UNAUTHENTICATED molbuilder -- where every file endpoint is
    already exposed, which `_enforce_tls_for_remote_bind` calls "two attacks
    in one".
    """
    import ipaddress

    from flask import request

    if is_admin_request():
        return True
    from .auth import sign_in_is_configured
    if sign_in_is_configured(current_app):
        return False        # sign-in IS configured: rule 1 is the only way
    try:
        peer = ipaddress.ip_address(request.remote_addr or "")
    except ValueError:
        return False
    return peer.is_loopback and _asked_by_a_loopback_name()


def _asked_by_a_loopback_name() -> bool:
    """Was this page asked for by a LOOPBACK NAME -- ``localhost``, or a
    loopback address -- as the browser's own ``Host`` says?

    A loopback PEER is not enough on its own: a web page from anywhere whose
    name its owner points at 127.0.0.1 (DNS rebinding) is fetched by the
    browser on this machine, so its requests arrive from loopback too -- and
    rule 2 would hand it the notebook.  What tells it apart is the name it
    was asked by, which is that page's own (`jupyter.md` § 6).
    """
    from ..serve_daemon import is_loopback
    from .blueprints._shared import host_and_port
    return is_loopback(host_and_port()[0])


def refuse_running_code():
    """THE GATE ON RUNNING CODE ON THIS MACHINE -- the notebook's control
    routes and its pass-through, and every route of the Jobs tab
    (`access-control.md` § 2.0; `jupyter.md` § 5.2, § 6; `tabs.md` § 4a)
    -- its ONE refusal, or ``None`` to proceed.

    Returns a ready ``(body, status)`` -- 404 when there is no supervisor to
    ask, 403 when there is one and this caller may not run code here, or
    the request comes from another page.

    **One sentence for every route it guards** (`access-control.md`
    § 2.0): the same gate and the same condition give the same answer -- so
    no sentence names the notebook, or any other route it guards.
    """
    from ..identity import as_typed
    if not is_supervised():
        return err(
            "this molbuilder has no supervisor to ask: it was started with "
            "`serve foreground` or `--no-supervise`.  "
            f"`{as_typed('serve', 'start')}` gives it one.",
            404)
    if not may_run_code():
        return err(
            "admin auth required: this runs code as the account serving "
            "this page.  Sign in -- or, if an `admin` section in "
            "molbuilder.json names addresses, sign in as one of them.",
            403)
    if not _from_this_page():
        return err(
            "refused: this request comes from another page (its Origin), "
            "and only this one may run code here.",
            403)
    return None


def _from_this_page() -> bool:
    """Does the request come from this page -- no ``Origin``, or one naming
    the host it was sent to?

    Jupyter makes this check itself, and skips it for a request it sees as
    token-authenticated -- every request the pass-through forwards -- so the
    gate makes it (`jupyter.md` § 6); and a launch, a stop or a cancel from
    another page is refused alike.
    """
    from urllib.parse import urlsplit

    from flask import request
    origin = request.headers.get("Origin")
    return origin is None or urlsplit(origin).netloc == request.host
