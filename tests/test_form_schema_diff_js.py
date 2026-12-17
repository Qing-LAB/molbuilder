"""``formSchema.diffFromDefaults`` — which parameters are not at the
catalogue's recommended value, and what each would go back to.

**Why the tab does not do this itself.**  The comparison needs both
halves that ``form-schema.js`` already owns: what the DOM currently
holds (``collectForm``) and what the schema says.  A tab comparing them
would need its own reader for every field kind this module handles —
checkbox, int, number, select, tri-select, text, int-triple — which is
the drift a shared module exists to prevent.

**Why a per-parameter list rather than one Reset button.**  A 4×4×1
k-grid and a stale mixing weight sit in the same form and look the same
to a button.  The real folder that prompted this work
(``BDT-Au/optimization/HPC-BDT-Au111``) had three deliberate
differences and two that came along from an older session; a single
reset would have discarded the surface k-grid to fix the mixing weight.

Behavioural tests run through Playwright against the real module on a
page the app serves -- as ``test_form_schema_setvalues_js.py`` does -- so a
regression in any field-kind branch surfaces here.
"""
from __future__ import annotations

from support.form_schema_page import mounted


SCHEMA = {
    "sections": [{
        "id": "main", "title": "Main",
        "fields": [
            {"name": "flag", "id": "f-flag", "kind": "checkbox",
             "label": "Flag", "default": False},
            {"name": "mesh_cutoff", "id": "f-mesh", "kind": "number",
             "label": "Mesh cutoff", "default": 300.0, "unit": "Ry"},
            {"name": "mixing_weight", "id": "f-mix", "kind": "number",
             "label": "Mixing weight", "default": 0.02},
            {"name": "relax_type", "id": "f-relax", "kind": "select",
             "label": "Relax type", "default": "CG",
             "choices": ["CG", "Broyden"]},
            {"name": "kgrid", "id": "f-kgrid", "kind": "int-triple",
             "label": "K-grid", "default": [1, 1, 1],
             "labels": ["x", "y", "z"]},
            # No default: there is nothing to recommend, so it must never
            # be offered — resetting it would blank a value on the user's
            # behalf.
            {"name": "note", "id": "f-note", "kind": "text",
             "label": "Note", "default": None},
        ],
    }],
}


def _diff(page):
    return page.evaluate(
        "() => window.molbuilder.formSchema.diffFromDefaults("
        "  document.getElementById('container'), window.__schema)"
    )


def _set(page, values):
    page.evaluate(
        "(v) => window.molbuilder.formSchema.setValues("
        "  document.getElementById('container'), window.__schema, v)",
        values,
    )


# ------------------------------------------------------------------ #
# behaviour
# ------------------------------------------------------------------ #

def test_a_freshly_rendered_form_differs_in_nothing(page, app_at):
    """A fresh form holds nothing -- every field blank, not chosen, so the
    recommendation is what applies (form-schema.md § 1.1) -- and the panel
    must start empty.  A form that reports differences before anybody has
    touched it is the failure that makes the whole feature noise."""
    mounted(page, app_at, SCHEMA)
    assert _diff(page) == []


def test_it_names_the_changed_parameter_and_what_it_goes_back_to(page,
                                                                app_at):
    mounted(page, app_at, SCHEMA)
    _set(page, {"mesh_cutoff": 450.0})
    diffs = _diff(page)
    assert [d["name"] for d in diffs] == ["mesh_cutoff"]
    d = diffs[0]
    assert d["current"] == 450.0
    assert d["recommended"] == 300.0
    assert d["label"] == "Mesh cutoff" and d["unit"] == "Ry"


def test_the_composite_kinds_are_compared_as_wholes(page, app_at):
    """A k-grid is one decision, not three.  Comparing element-wise would
    report `kgrid` three times and reset it a third at a time."""
    mounted(page, app_at, SCHEMA)
    _set(page, {"kgrid": [4, 4, 1]})
    diffs = _diff(page)
    assert [d["name"] for d in diffs] == ["kgrid"]
    assert diffs[0]["current"] == [4, 4, 1]
    assert diffs[0]["recommended"] == [1, 1, 1]


def test_a_number_typed_as_text_is_not_a_difference(page, app_at):
    """An input reads back as a string.  Comparing JSON alone would make
    "300" ≠ 300 and flag every numeric field the moment it is focused —
    a panel that cries wolf is one nobody reads."""
    mounted(page, app_at, SCHEMA)
    page.evaluate(
        "() => { const el = document.getElementById('f-mesh');"
        "        el.value = '300';"
        "        el.dispatchEvent(new Event('change', {bubbles: true})); }"
    )
    assert [d["name"] for d in _diff(page)] == []


def test_a_field_with_no_default_is_never_offered(page, app_at):
    """There is nothing to recommend, so 'reset' would mean blanking it."""
    mounted(page, app_at, SCHEMA)
    _set(page, {"note": "anything at all"})
    assert "note" not in [d["name"] for d in _diff(page)]


def test_resetting_one_leaves_the_others_alone(page, app_at):
    """The whole reason this is a list: a deliberate k-grid survives while
    a stale mixing weight goes back.  This is the HPC-BDT-Au111 case."""
    mounted(page, app_at, SCHEMA)
    _set(page, {"kgrid": [4, 4, 1], "mixing_weight": 0.1})
    assert sorted(d["name"] for d in _diff(page)) == ["kgrid", "mixing_weight"]

    # what the panel's Reset does, through the same public verb: back to
    # blank -- not chosen, so the recommendation applies and the template
    # records it as nobody's (typing 0.02 in would record it as yours).
    _set(page, {"mixing_weight": None})
    diffs = _diff(page)
    assert [d["name"] for d in diffs] == ["kgrid"], (
        "resetting one parameter disturbed another")
    assert diffs[0]["current"] == [4, 4, 1]


def test_booleans_compare_without_a_number_detour(page, app_at):
    """`false` and `0` are not the same answer, and Number(false) === 0
    would quietly merge them."""
    mounted(page, app_at, SCHEMA)
    _set(page, {"flag": True})
    assert [d["name"] for d in _diff(page)] == ["flag"]
    assert _diff(page)[0]["current"] is True


def test_each_value_is_said_in_the_servers_words(page, app_at):
    """`form-schema.md` § 1.1; `template.value_labels`: a switch is *on* /
    *off*, a choice its words, a value its unit -- in the diff the
    Recommended panel draws and in a three-way switch's options alike.
    THE SILENT FAILURE: the three-way switch saying *yes* / *no* and the
    panel its own copy of the words, where the server says *on* / *off*."""
    schema = {"sections": [{"id": "main", "title": "Main", "fields": [
        {"name": "flag", "id": "f-flag", "kind": "checkbox",
         "label": "Flag", "default": False,
         "choice_labels": {"true": "on", "false": "off"}},
        {"name": "mesh_cutoff", "id": "f-mesh", "kind": "number",
         "label": "Mesh cutoff", "default": 300.0, "unit": "Ry"},
        {"name": "relax_type", "id": "f-relax", "kind": "select",
         "label": "Relax type", "default": "CG",
         "choices": ["CG", "Broyden"],
         "choice_labels": {"CG": "conjugate gradients",
                           "Broyden": "Broyden mixing"}},
        {"name": "must", "id": "f-must", "kind": "tri-select",
         "label": "Must converge", "default": None, "null_label": "auto",
         "choices": ["auto", "true", "false"],
         "choice_labels": {"true": "on", "false": "off"}},
    ]}]}
    mounted(page, app_at, schema)
    options = page.eval_on_selector_all(
        "#f-must option", "os => os.map(o => o.textContent)")
    assert options == ["auto", "on", "off"], options
    page.evaluate(
        "(v) => window.molbuilder.formSchema.setValues("
        "document.getElementById('container'), window.__schema, v)",
        {"flag": True, "mesh_cutoff": 400.0, "relax_type": "Broyden"})
    said = {d["name"]: (d["current_words"], d["recommended_words"])
            for d in _diff(page)}
    assert said == {"flag": ("on", "off"),
                    "mesh_cutoff": ("400 Ry", "300 Ry"),
                    "relax_type": ("Broyden mixing", "conjugate gradients")}, said
