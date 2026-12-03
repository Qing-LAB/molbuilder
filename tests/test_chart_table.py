"""The chart table (`model/datafiles.md` § 5b, § 9.7): what each chart on the
Results page draws, as a data file holds it."""
from __future__ import annotations

import json

import pytest


def test_every_residual_a_run_converges_on_is_a_curve_and_a_threshold_of_its_chart():
    """Every residual an engine declares a criterion for -- the SCF residuals
    chart draws each, and each one's tolerance line (`web/trajectory.md`
    § 3.0) -- is a curve and a threshold the residuals chart may export,
    and the table loads whole (`chartdata.table`).  The silent failure: a
    residual an engine adds, drawn on the chart and refused as a person
    presses its Export."""
    from molbuilder.chartdata import table
    from molbuilder.parse.engines import molwatch_grammar, siesta_grammar
    chart = table().charts["scf-residuals"]
    drawn = {r["key"] for g in (siesta_grammar, molwatch_grammar)
             for r in g.SCF_RESIDUALS if r["criterion"]}
    assert drawn <= set(chart.tags), drawn - set(chart.tags)
    assert drawn <= set(chart.marks), drawn - set(chart.marks)


#: A CURVE'S VALUES AS A BODY MAY CARRY THEM, a row each, and whether the
#: chart's export takes them (`model/datafiles.md` § 5b): the page's -- a
#: finite number or a gap, its NaN written as null -- taken, the gap the
#: fill; a NaN or an infinity literal, which another client can still send,
#: and a truth value, refused, naming the curve and the value.
_CHART_VALUES = {
    "the page's numbers and a gap": ("[0.5, null, 2.0]", None),
    "a NaN literal": ("[0.5, NaN, 2.0]", "holds nan"),
    "an infinity literal": ("[0.5, Infinity, 2.0]", "holds inf"),
    "a truth value": ("[0.5, true, 2.0]", "holds True"),
}


@pytest.mark.parametrize("row", list(_CHART_VALUES))
def test_a_charts_export_takes_finite_numbers_and_gaps_alone(
        row, web_client, isolated_projects_root, monkeypatch):
    """`model/datafiles.md` § 5b: what a chart drew is exported as its
    numbers -- each a finite number, by the one reading of a number
    (`units.finite_number`), a gap the fill -- and a value that is no
    finite number is refused by name, naming the curve.  On the carried
    methanol's spectrum chart, one Raman-strength curve.  THE SILENT
    FAILURE: a NaN read as a gap the chart never drew, an infinity written
    into the file as a value, or a truth value as 1."""
    from conftest import point_the_one_door_at
    from molbuilder.projects import find_projects_root
    from support.real_runs import carried
    values, refused = _CHART_VALUES[row]
    run = carried(isolated_projects_root, "methanol") / "01_freq" / "run-0"
    point_the_one_door_at(find_projects_root(run).parent, monkeypatch.setenv)
    body = ('{"path": ' + json.dumps(str(run)) + ', "chart": "spectrum", '
            '"chosen": {}, "marks": [], "curves": [{"tag": "raman_strength", '
            '"name": "Raman", "x": [1000.0, 1500.0, 3000.0], "y": '
            + values + '}]}')
    r = web_client.post("/api/export/chart?format=csv", data=body,
                        content_type="application/json")
    if refused is None:
        assert r.status_code == 200, r.get_json()
    else:
        assert r.status_code == 400, r.status_code
        error = r.get_json()["error"]
        assert "curve 0's y" in error and refused in error, error
