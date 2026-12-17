"""THE way a browser test asks the form module (`lib/form-schema.js`,
`web/form-schema.md`) on a page the app serves: the module and its DOM
helper as shipped, a schema of the test's own rendered into a box of the
test's own on that page (`mounted`).
"""
from __future__ import annotations

from support.sidebar import WAIT_MS

#: THE PAGE THE FORM MODULE IS ASKED ON: one the app serves that loads it
#: and its DOM helper as shipped (`/structure-optimization`, the
#: optimization tab), from the app on a live server (`conftest.app_at`).
PAGE = "/structure-optimization"

#: The test's own box on that page, for the schema it renders.
_BOX = ("() => { if (!document.getElementById('container')) {"
        " const c = document.createElement('div'); c.id = 'container';"
        " document.body.appendChild(c); } }")


def mounted(page, base: str, schema: dict, **opts) -> None:
    """``schema`` rendered (with ``renderForm``'s ``opts``) into the test's
    own box, ``#container``, on :data:`PAGE` as the app at ``base`` serves
    it, once the form module is there; the schema kept as
    ``window.__schema`` for the test's own calls."""
    page.goto(base + PAGE, wait_until="domcontentloaded")
    page.wait_for_function(
        "() => window.molbuilder && window.molbuilder.formSchema"
        "      && typeof window.molbuilder.formSchema.renderForm"
        "             === 'function'",
        timeout=WAIT_MS,
    )
    page.evaluate(_BOX)
    page.evaluate(
        "([schema, opts]) => {"
        "  const c = document.getElementById('container');"
        "  window.molbuilder.formSchema.renderForm(c, schema, opts);"
        "  window.__schema = schema;"
        "}",
        [schema, opts],
    )
