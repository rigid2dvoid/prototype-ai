"""Pengujian form demo dan integrasi dengan demo lama."""

from __future__ import annotations

import pytest

from prototype_ai.catalog.methods import all_methods
from prototype_ai.catalog.projects import all_projects
from prototype_ai.tui.demo_runner import run_form
from prototype_ai.tui.forms import (
    ALL_FORMS,
    DECISION_TREE,
    METHOD_FORMS,
    PROJECT_FORMS,
    SUPERVISED_REGRESSION,
    method_forms,
    project_form,
)


def test_every_method_and_project_has_a_form():
    for method in all_methods():
        assert method_forms(method["id"]), method["id"]
    for project in all_projects():
        assert project_form(project["id"]).target_id == project["id"]


def test_form_ids_are_unique():
    assert len(ALL_FORMS) == len({form.id for form in ALL_FORMS.values()})
    assert set(METHOD_FORMS) == {method["id"] for method in all_methods()}
    assert set(PROJECT_FORMS) == {project["id"] for project in all_projects()}


def test_numeric_defaults_are_inside_limits():
    for form in ALL_FORMS.values():
        for field in form.fields:
            if field.kind in {"int", "float"}:
                if field.minimum is not None:
                    assert field.default >= field.minimum, (form.id, field.name)
                if field.maximum is not None:
                    assert field.default <= field.maximum, (form.id, field.name)


@pytest.mark.parametrize("form_id", sorted(ALL_FORMS))
def test_every_form_runs_with_defaults(form_id, form_defaults):
    form = ALL_FORMS[form_id]
    result = run_form(form, form_defaults(form))
    assert result.output
    assert result.leftover_answers == 0, f"{form_id} menyisakan {result.leftover_answers} jawaban"
    assert "Traceback" not in result.output
    assert len(result.output.splitlines()) > 10


def test_decision_tree_small_dataset_does_not_consume_extra_answers(form_defaults):
    values = form_defaults(DECISION_TREE)
    values["dataset"] = "1"
    result = run_form(DECISION_TREE, values)
    assert result.leftover_answers == 0
    assert "Pohon yang terbentuk" in result.output


def test_regression_form_uses_sleep_feature(form_defaults):
    values = form_defaults(SUPERVISED_REGRESSION)
    result = run_form(SUPERVISED_REGRESSION, values)
    assert result.leftover_answers == 0
    assert "sleep_hours" in result.output
    assert "R2" in result.output


def test_form_answers_can_be_modified(form_defaults):
    form = ALL_FORMS["project-expense-planner"]
    values = form_defaults(form)
    values["category"] = "1"
    values["planned"] = 50000
    result = run_form(form, values)
    assert result.leftover_answers == 0
    assert "Ringkasan kategori: Buku" in result.output
