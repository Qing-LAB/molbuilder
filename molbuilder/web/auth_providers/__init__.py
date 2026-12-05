"""Authentication backend implementations.

Each backend "kind" (google, github, microsoft, orcid, cas) has its
own module under this package.  ``auth.py`` calls :func:`start_flow`,
:func:`finish_oauth` and :func:`finish_cas` here; this module
dispatches to the appropriate backend.

The runtime contract between ``auth.py`` and a backend module:

* ``start_flow(app, entry)`` -- called from ``/login/<provider_id>``.
  Returns a Flask response that redirects the browser to the
  identity provider.  May raise ``ImportError`` if the backend's
  third-party dependency (e.g., authlib for OAuth, python-cas for
  CAS) isn't installed -- the caller surfaces the install hint.

* ``finish_flow(app, entry)`` -- called from the provider's callback
  route (``/oauth-callback/<provider_id>`` or
  ``/cas-callback/<provider_id>``).  Returns a Flask response that
  either redirects to the originally-requested URL (on successful
  sign-in) or renders an error page (on failure / not in allowlist).
  Concretely: on success the backend extracts an email + minimal
  profile dict, then calls ``auth.authenticate(...)`` which sets the
  session cookie and returns the post-login redirect.

Adding a new kind = its row in ``runtime_config._PROVIDER_KINDS`` -- its
validator, the keys its entry holds, and the module here that signs a person
in with it -- and, for a new OAuth kind, its record in ``oauth._KINDS``; a
new module here has the same two entry points.
"""
from __future__ import annotations

from typing import Mapping

from ...runtime_config import OAUTH_KINDS, provider_backend


def start_flow(app, entry: Mapping):
    """Dispatch /login/<provider_id> to the right backend."""
    # THE KIND'S MODULE, its row's (`runtime_config._PROVIDER_KINDS`); a kind
    # the schema refused never reaches here.
    from importlib import import_module
    backend = import_module(f".{provider_backend(entry['kind'])}",
                            __package__)
    return backend.start_flow(app, entry)


def finish_oauth(app, entry: Mapping):
    """Dispatch /oauth-callback/<provider_id> to the OAuth backend."""
    if entry["kind"] not in OAUTH_KINDS:
        # Route mismatch: a CAS provider should never land here.
        from flask import abort
        abort(404)
    from . import oauth
    return oauth.finish_flow(app, entry)


def finish_cas(app, entry: Mapping):
    """Dispatch /cas-callback/<provider_id> to the CAS backend."""
    if provider_backend(entry["kind"]) != "cas":
        from flask import abort
        abort(404)
    from . import cas
    return cas.finish_flow(app, entry)
