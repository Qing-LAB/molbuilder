"""What a contract states, run through the code: the Task setup tab
refusing a folder with two templates.
"""
from __future__ import annotations


# --------------------------------------------------------------------- #
#  The template file has ONE door                                        #
# --------------------------------------------------------------------- #

def test_a_folder_holding_two_templates_is_refused_by_the_tab_not_picked(
        web_client, tmp_path, monkeypatch):
    """**A calculation folder with a second template: the Task-setup tab
    refuses and names both** -- it never picks one.

    `engines/template.md` § 4.3 / `job-contracts.md` § 6.3 name the file
    ``<label>.template.toml``: ``template_file.template_path`` forms it and
    ``template_file.of`` finds it, refusing a folder that holds two.
    SEVEN call sites formed it themselves until 2026-08-17, in two
    incompatible ways -- from ``task.json``'s label, and by
    ``sorted(glob("*.template.toml"))[0]`` -- so a folder holding two
    templates had the web tab and ``prep`` reading DIFFERENT FILES, and the
    values the tab showed were not the values the job would run.

    Asked of the route a person's tab calls, on a calculation `molbuilder describe`
    wrote, with a leftover template dropped beside it.

    MUTATION THIS MUST FAIL AGAINST: the tab's lookup going back to
    ``sorted(folder.glob("*.template.toml"))[0]``.
    """
    from molbuilder.template_file import template_path
    from support.road import described, road_tree

    calc = described(road_tree(tmp_path, monkeypatch, engine="pyscf"),
                     engine="pyscf")
    own = template_path(calc, "H2")
    assert own.is_file(), sorted(p.name for p in calc.iterdir())
    (calc / "x.template.toml").write_text(own.read_text())

    resp = web_client.get(f"/api/task-setup/folder?dir={calc}")
    body = resp.get_json()["template"]
    assert body["ok"] is False, (
        f"a folder holding two templates was answered: {body}")
    assert own.name in body["error"] and "x.template.toml" in body["error"], (
        f"the refusal must name BOTH templates so the person can remove the "
        f"leftover: {body['error']!r}")
