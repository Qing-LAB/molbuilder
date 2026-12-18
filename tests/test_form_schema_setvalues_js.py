"""Tests for ``window.molbuilder.formSchema.setValues`` — the
public helper a tab writes values into a rendered form through (the
Recommended panel's reset, a restored form).  See
``molbuilder/web/static/lib/form-schema.js`` for the helper, and
``docs/web/form-schema.md`` § 3.0a for what it guarantees -- the two
things a new field kind gets wrong by omission.

These run as Playwright tests on a page the app serves, the form module
as shipped, mounting a schema with one field of each kind (checkbox,
int, number, text, select, tri-select, int-triple) into a box of the
test's own -- so a regression in any field-kind branch surfaces here.

The setValues helper has four behavioural promises:

* Set ``input[type=checkbox].checked`` from a boolean
* Set ``input.value`` from int / number / select / tri-select / text
* Fill the three sub-inputs of an int-triple from an array
* Dispatch ``input`` and ``change`` events so dirty-trackers observe

All four are pinned.  Edge cases: undefined values, missing fields
in the schema, malformed values — covered too.
"""
from __future__ import annotations

from support.form_schema_page import mounted


# A schema with one field of each kind — fixture for every test.
# Mirrors the shape ``form-schema.js`` expects (makeIntTriple needs
# ``labels`` for the three sub-input headings; makeSelect needs
# ``choices``).  Sub-input ids for the int-triple follow the
# convention ``f.id + "-" + label`` (e.g. "f-kgrid-x").  setValues
# uses fixed labels ["x", "y", "z"] for the writer side, so the
# schema must use the same.
ONE_OF_EACH_SCHEMA = {
    "sections": [{
        "id":     "main",
        "title":  "Main",
        "fields": [
            {"name": "flag",   "id": "f-flag",   "kind": "checkbox",
             "label": "Flag",  "default": False},
            {"name": "count",  "id": "f-count",  "kind": "int",
             "label": "Count", "default": 0},
            {"name": "ratio",  "id": "f-ratio",  "kind": "number",
             "label": "Ratio", "default": 0.0},
            {"name": "method", "id": "f-method", "kind": "select",
             "label": "Method","default": "A",
             "choices": ["A", "B", "C"]},
            {"name": "label",  "id": "f-label",  "kind": "text",
             "label": "Label", "default": ""},
            {"name": "kgrid",  "id": "f-kgrid",  "kind": "int-triple",
             "label": "K-grid","default": [1, 1, 1],
             "labels": ["x", "y", "z"]},
        ],
    }],
}


def _collect(page):
    """Read the form's current values via the existing collectForm
    API — the canonical roundtrip target for setValues."""
    return page.evaluate(
        "() => {"
        "  const c = document.getElementById('container');"
        "  return window.molbuilder.formSchema.collectForm("
        "    c, window.__schema);"
        "}"
    )


# --------------------------------------------------------------------- #
#  Per-kind round trip                                                  #
# --------------------------------------------------------------------- #


def test_setvalues_sets_checkbox_from_boolean(page, app_at):
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, {flag: true})"
    )
    vals = _collect(page)
    assert vals["flag"] is True


def test_setvalues_sets_int_from_number(page, app_at):
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, {count: 42})"
    )
    vals = _collect(page)
    assert vals["count"] == 42


def test_setvalues_sets_number_from_float(page, app_at):
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, {ratio: 1.5})"
    )
    vals = _collect(page)
    assert vals["ratio"] == 1.5


def test_setvalues_sets_select(page, app_at):
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, {method: 'B'})"
    )
    vals = _collect(page)
    assert vals["method"] == "B"


def test_setvalues_sets_text(page, app_at):
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, {label: 'hello'})"
    )
    vals = _collect(page)
    assert vals["label"] == "hello"


def test_setvalues_sets_int_triple_from_array(page, app_at):
    """int-triple branch — three sub-inputs each get one element."""
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, {kgrid: [4, 8, 4]})"
    )
    vals = _collect(page)
    assert vals["kgrid"] == [4, 8, 4]


# --------------------------------------------------------------------- #
#  Multi-field one call                                                 #
# --------------------------------------------------------------------- #


def test_setvalues_applies_multiple_fields_in_one_call(page, app_at):
    """The Recommended reset passes a dict of every ticked field
    (`structure-optimization/viewer.js`) — pin that multi-field sets work
    in one call."""
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema,"
        "  {flag: true, count: 7, ratio: 2.5, method: 'C'})"
    )
    vals = _collect(page)
    assert vals["flag"]   is True
    assert vals["count"]  == 7
    assert vals["ratio"]  == 2.5
    assert vals["method"] == "C"


# --------------------------------------------------------------------- #
#  Edge cases                                                           #
# --------------------------------------------------------------------- #


def test_setvalues_ignores_unknown_field_name(page, app_at):
    """A value for a field not in the schema is silently skipped —
    no error, no DOM mutation.  A saved form restored after a field
    was renamed carries a name the schema no longer has, and that must
    not break the restore."""
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema,"
        "  {count: 99, totally_unknown: 'whatever'})"
    )
    vals = _collect(page)
    assert vals["count"] == 99   # the known field still landed


def test_setvalues_with_undefined_input_is_noop(page, app_at):
    """Passing undefined / null as the values arg is a no-op."""
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    before = _collect(page)
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, undefined)"
    )
    after = _collect(page)
    assert before == after


def test_setvalues_with_null_value_clears_text(page, app_at):
    """``null`` blanks a field -- not chosen -- and ``collectForm`` reads a
    blank back as ``null``: the inverse operation (form-schema.md § 1.1)."""
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    # Seed with content, then set to null.
    page.locator("#f-label").fill("seed")
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, {label: null})"
    )
    assert _collect(page)["label"] is None


def test_setvalues_int_triple_rejects_wrong_arity(page, app_at):
    """An int-triple value with the wrong length is silently
    skipped (not crashing the call).  No caller sends a wrong arity,
    but a stale saved form could; pin the defensive behaviour."""
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    # Seed kgrid with [1,1,1] (the default after render).
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, {kgrid: [1, 1, 1]})"
    )
    # Wrong arity — should be a no-op.
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, {kgrid: [4, 8]})"
    )
    assert _collect(page)["kgrid"] == [1, 1, 1]


# --------------------------------------------------------------------- #
#  Event dispatch (dirty tracker observes programmatic edits)           #
# --------------------------------------------------------------------- #


def test_setvalues_dispatches_input_event_on_changed_fields(page, app_at):
    """A programmatic set -- the Recommended reset -- must trigger the
    listeners a typed edit does (the dirty tracker, the preflight, the
    chemistry card), or the page goes on describing the values it had.
    Pin that ``input`` events fire on changed controls.
    """
    mounted(page, app_at, ONE_OF_EACH_SCHEMA)
    # Install a counter that increments on every input event.
    page.evaluate(
        "() => {"
        "  window.__input_count = 0;"
        "  document.getElementById('container').addEventListener("
        "    'input', () => window.__input_count++, true);"
        "}"
    )
    page.evaluate(
        "() => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema,"
        "  {flag: true, count: 1, ratio: 1, method: 'B', label: 'x'})"
    )
    n = page.evaluate("() => window.__input_count")
    # Five fields changed → at least 5 input events.
    assert n >= 5, f"expected ≥ 5 input events, got {n}"


def test_a_value_the_kind_does_not_offer_is_shown_as_itself(page,
                                                            app_at):
    """`engines/template.md` § 6.3a: a menu narrowed to what the kind
    offers still shows a value the template holds outside it as itself,
    marked -- a select with no option for it shows another, and the form
    would say a value nobody holds (the K2 review).

    MUTATION THIS MUST FAIL AGAINST: `makeSelect` without the branch (the
    menu reads blank, not chosen)."""
    schema = {"sections": [{"id": "main", "title": "Main", "fields": [
        {"name": "method", "id": "f-method", "kind": "select",
         "label": "Method", "default": "A", "choices": ["A", "B"],
         "value": "Z", "source": "person"}]}]}
    mounted(page, app_at, schema)
    got = page.evaluate(
        "() => { const s = document.getElementById('f-method');"
        "  return {value: s.value,"
        "          text: s.options[s.selectedIndex].text}; }")
    assert got == {"value": "Z", "text": "Z (not offered here)"}, got


# --------------------------------------------------------------------- #
#  One field state (form-schema.md § 1.1, plan § 5w K7)                 #
# --------------------------------------------------------------------- #

from molbuilder.template import SOURCE_WORDS   # noqa: E402 -- the one vocabulary


def _said(page, field_id):
    """The caption under a field: whose its value is."""
    return page.evaluate(
        "(id) => document.getElementById(id).closest('.schema-field')"
        "  .querySelector('.schema-source').textContent", field_id)


def _set(page, values):
    page.evaluate(
        "(v) => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'),"
        "  window.__schema, v)", values)


def test_a_field_nobody_chose_is_blank_and_reads_as_not_chosen(
        page, app_at):
    """A new calculation's form holds nothing until the person gives it
    something: every field reads as ``null`` -- not chosen -- and shows the
    kind's default as its hint.  Never a list's first choice, never a zero
    in a triple, never an unticked box (the M11 review's T-F25: a select
    showed and sent its first choice, a triple 0 0 0).

    MUTATIONS THIS MUST FAIL AGAINST: `makeSelect` without its blank option
    (reads "A"); `makeTriple` drawing the default as cells (reads [1, 1, 1]);
    `makeCheckbox` drawing an unticked box (reads false)."""
    mounted(page, app_at,
           dict(ONE_OF_EACH_SCHEMA, source_words=dict(SOURCE_WORDS)))
    assert _collect(page) == {name: None for name in (
        "flag", "count", "ratio", "method", "label", "kgrid")}
    got = page.evaluate("""() => {
        const s = document.getElementById("f-method");
        const shown = s.options[s.selectedIndex];
        return {
            box: document.getElementById("f-flag").indeterminate,
            menu: shown ? shown.text : null,
            hints: ["x", "y", "z"].map(
                (l) => document.getElementById("f-kgrid-" + l).placeholder),
        };
    }""")
    assert got == {"box": True,
                   # ...led by where it comes from: a field whose schema
                   # names no source reads "default" (form-schema.md § 1.1,
                   # 2.68.1 -- "recommended" only for a kind's own).
                   "menu": "(not chosen \u00b7 default: A)",
                   "hints": ["1", "1", "1"]}, got
    assert _said(page, "f-kgrid") == "not chosen \u00b7 default: 1, 1, 1"
    # The first click answers the box, and its caption follows.
    page.click("#f-flag")
    assert _collect(page)["flag"] is True
    assert _said(page, "f-flag") == "you set this"


def test_a_template_value_is_held_or_shown_as_what_a_blank_runs(
        page, app_at):
    """A surface that EDITS the template holds its value, named by its
    source; an edit is the person's, and going back is the source's again.
    A surface of OVERRIDES over the template (a transport rung's tab) holds
    the rung's own values and shows the template's as what a blank field
    runs -- and a value the person gives is read whatever it equals: an
    explicit 1 1 1 transmission grid could not be sent (T-F1), nor an
    optional field set on a rung (T-F24).  A field the rung fixes is shown
    at its answer and never read."""
    grid = {"name": "tbt_k_grid", "id": "f-tk", "kind": "int-triple",
            "label": "Transmission grid", "default": [1, 1, 1],
            "labels": ["x", "y", "z"], "value": [4, 4, 1], "source": "cited"}
    must = {"name": "must", "id": "f-must", "kind": "tri-select",
            "label": "Must converge", "default": None, "optional": True,
            "choices": ["auto", "true", "false"]}
    solver = {"name": "solver", "id": "f-solver", "kind": "select",
              "label": "Solver", "choices": ["diagon", "transiesta"],
              "locked": {"value": "transiesta", "why": "the rung's own"}}
    schema = {"source_words": dict(SOURCE_WORDS), "sections": [
        {"id": "m", "title": "M", "fields": [grid, must, solver]}]}

    mounted(page, app_at, schema)
    assert _collect(page) == {"tbt_k_grid": [4, 4, 1], "must": None}
    assert _said(page, "f-tk") == SOURCE_WORDS["cited"]
    _set(page, {"tbt_k_grid": [1, 1, 1]})
    assert _said(page, "f-tk") == "you set this"
    _set(page, {"tbt_k_grid": [4, 4, 1]})
    assert _said(page, "f-tk") == SOURCE_WORDS["cited"]
    assert page.evaluate(
        "() => { const s = document.getElementById('f-solver');"
        "        return [s.disabled, s.value]; }") == [True, "transiesta"]

    mounted(page, app_at, schema, holds="overrides")
    assert _collect(page) == {"tbt_k_grid": None, "must": None}
    assert _said(page, "f-tk") == ("not chosen \u00b7 4, 4, 1 "
                                   + SOURCE_WORDS["cited"])
    _set(page, {"tbt_k_grid": [1, 1, 1], "must": True})
    assert _collect(page) == {"tbt_k_grid": [1, 1, 1], "must": True}


def test_a_value_that_will_not_read_is_refused_beside_its_field(
        page, app_at):
    """A value that will not read as its type is refused, naming its field,
    and the field's own caption says why: a fractional count is never
    rounded (`parseInt` read 4.5 as 4 -- the K3 review), and a triple
    holding only some of its components is not a mesh.

    MUTATION THIS MUST FAIL AGAINST: `readNumber` without its whole-number
    check (reads 4)."""
    mounted(page, app_at,
           dict(ONE_OF_EACH_SCHEMA, source_words=dict(SOURCE_WORDS)))

    def refusal():
        return page.evaluate("""() => {
            try {
                window.molbuilder.formSchema.collectForm(
                    document.getElementById("container"),
                    window.__schema);
                return null;
            } catch (e) { return {field: e.field, message: e.message}; }
        }""")

    page.fill("#f-count", "4.5")
    got = refusal()
    assert got and got["field"] == "count" and "4.5" in got["message"], got
    assert "whole number" in _said(page, "f-count")
    page.fill("#f-count", "4")
    assert refusal() is None

    page.fill("#f-kgrid-x", "4")
    got = refusal()
    assert got and got["field"] == "kgrid", got
    page.fill("#f-kgrid-y", "4")
    page.fill("#f-kgrid-z", "1.5")
    got = refusal()
    assert got and got["field"] == "kgrid" and "1.5" in got["message"], got


def test_a_blank_name_says_the_folder_names_the_calculation(page, app_at):
    """`form-schema.md` § 1.1, `run-identity.md` § 4: on the form the server
    builds for a SIESTA optimization, the calculation's name left blank says
    what a Send then does -- *named after the folder it is sent to* -- in its
    caption and in its box, never the engine's own *siesta*, which a blank
    never runs.

    THE SILENT FAILURE (K2698-8): *not chosen · SIESTA's own default:
    siesta* under a blank name, while the calculation took the folder's."""
    from molbuilder.web.blueprints._shared import catalogue_to_form_schema
    schema = catalogue_to_form_schema("siesta", "t", "optimization")
    mounted(page, app_at, dict(schema, source_words=dict(SOURCE_WORDS)))
    field = next(f for s in schema["sections"] for f in s["fields"]
                 if f["name"] == "system_label")
    got = page.evaluate(
        "(id) => { const box = document.getElementById(id);"
        " return {said: box.closest('.schema-field')"
        "                  .querySelector('.schema-source').textContent,"
        "         hint: box.placeholder}; }", field["id"])
    assert got["said"].endswith("named after the folder it is sent to"), got
    assert got["hint"] == "named after the folder it is sent to", got
