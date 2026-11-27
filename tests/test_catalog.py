"""Pengujian katalog proyek, metode, dan dataset."""

from __future__ import annotations

from pathlib import Path

from prototype_ai.catalog.methods import METHOD_ORDER, all_methods, validate_methods
from prototype_ai.catalog.projects import (
    all_projects,
    get_project_by_number,
    projects_by_category,
    validate_catalog,
)
from prototype_ai.data.loader import check_datasets, dataset_path, load_csv
from prototype_ai.data.registry import DATASETS, all_datasets
from prototype_ai.methods import get_method_module


def test_twelve_projects_and_seven_methods():
    assert len(all_projects()) == 12
    assert len(all_methods()) == 7
    assert METHOD_ORDER == [
        "supervised",
        "decision_tree",
        "neural_network",
        "clustering",
        "q_learning",
        "fuzzy",
        "nlp",
    ]


def test_catalog_and_methods_are_consistent():
    assert validate_catalog() == []
    assert validate_methods() == []


def test_project_numbers_and_categories():
    numbers = [project["number"] for project in all_projects()]
    assert numbers == list(range(1, 13))
    grouped = projects_by_category()
    assert len(grouped["Pendidikan"]) == 6
    assert len(grouped["Produktivitas"]) == 6
    assert get_project_by_number(1)["name"] == "Student Performance Analyzer"
    assert get_project_by_number(12)["name"] == "Smart Expense Planner"


def test_every_project_has_three_methods_and_relationships():
    for project in all_projects():
        assert len(project["methods"]) == 3
        assert len(project["relationships"]) >= 2
        assert all(method["reason"].strip() for method in project["methods"])
        assert all(method["role"].strip() for method in project["methods"])


def test_datasets_are_traceable_and_loadable():
    assert check_datasets() == []
    for dataset in all_datasets():
        path = dataset_path(dataset["path"])
        assert path.is_file()
        assert path.stat().st_size > 0
        assert dataset["columns"]
        assert dataset["used_by"]
    assert len(DATASETS) == 16


def test_project_datasets_have_expected_rows():
    rows = load_csv("education/student_performance.csv")
    assert len(rows) == 24
    assert {"study_hours", "attendance", "prior_score", "passed"} <= set(rows[0])
    feedback = load_csv("education/student_feedback.csv")
    assert len(feedback) == 24
    assert {"text", "category", "sentiment"} <= set(feedback[0])


def test_method_content_sections_are_complete():
    required = {
        "definition",
        "intuition",
        "problems",
        "terms",
        "steps",
        "example",
        "pros",
        "cons",
        "when_fit",
        "when_not_fit",
        "internal",
    }
    for method in all_methods():
        content = get_method_module(method["id"]).CONTENT
        assert required <= set(content)
        assert len(content["example"]["walkthrough"]) >= 3


def test_repository_has_expected_top_level_files():
    root = Path(__file__).resolve().parents[1]
    for relative in ["pyproject.toml", "README.md", "LICENSE", ".gitignore"]:
        assert (root / relative).is_file()
    assert (root / "datasets" / "README.md").is_file()
