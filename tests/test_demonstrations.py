"""Pengujian demonstrasi metode dan proyek dengan input terskrip."""

from __future__ import annotations

import pytest

from prototype_ai.methods import get_method_module
from prototype_ai.projects import get_project_module

METHOD_CASES = [
    ("supervised", ["1", "", "", "", "", "", "", "n"], "Akurasi"),
    ("supervised", ["2", "", "", "", "", "", "", "", "n"], "R2"),
    ("decision_tree", ["2", "2", "3", "", "", "", "n"], "Information gain"),
    ("neural_network", ["", "", "", "", "", "", "", "n"], "Forward propagation"),
    ("clustering", ["", "", "", "", "", "n"], "Silhouette"),
    ("q_learning", ["", "", "", "", "", "", "", "", "n"], "Jalur greedy"),
    ("fuzzy", ["", "", "", "n", "n"], "Fuzzifikasi"),
    ("nlp", ["", "n"], "Stopword removal"),
]


@pytest.mark.parametrize("method_id,answers,expected", METHOD_CASES)
def test_method_demos_run_with_defaults(make_ui, method_id, answers, expected):
    ui = make_ui(answers)
    get_method_module(method_id).run_demo(ui)
    text = ui.output_text
    assert len(text) > 200
    assert expected in text
    assert "Traceback" not in text


PROJECT_CASES = [
    ("student-performance", ["", "", ""], "Regresi logistik"),
    ("adaptive-learning", ["", "", "", "2"], "Q-Learning"),
    ("student-feedback", ["", "n"], "clustering"),
    ("quiz-recommendation", ["", "", "2"], "Rekomendasi level"),
    ("academic-classifier", [""], "Naive Bayes"),
    ("vocabulary-assistant", [""], "Q-Learning"),
    ("task-prioritization", ["", "", "", ""], "Decision Tree"),
    ("productivity-analyzer", ["", "", "", "", ""], "kualitas hari"),
    ("schedule-assistant", ["", "", "", ""], "kelayakan slot"),
    ("note-organizer", [""], "kategori catatan"),
    ("habit-analyzer", ["1", "", "", "", "", ""], "supervised"),
    ("expense-planner", ["1", "", "", ""], "status anggaran"),
]


@pytest.mark.parametrize("project_id,answers,expected", PROJECT_CASES)
def test_project_demos_run_with_defaults(make_ui, project_id, answers, expected):
    ui = make_ui(answers)
    get_project_module(project_id).run_demo(ui)
    text = ui.output_text
    assert len(text) > 300
    assert expected.lower() in text.lower()


def test_supervised_demo_handles_invalid_numeric_input(make_ui):
    # Menu, lalu test_size tidak valid tiga kali, lalu nilai valid.
    ui = make_ui(["1", "bukan angka", "2.0", "0.25", "", "", "", "", "", "n"])
    get_method_module("supervised").run_demo(ui)
    text = ui.output_text
    assert "Masukkan bilangan" in text
    assert "Nilai maksimal" in text or "Nilai minimal" in text
    assert "Peluang lulus" in text


def test_decision_tree_demo_handles_invalid_menu(make_ui):
    ui = make_ui(["7", "1", "1", "2", "", "", "n"])
    get_method_module("decision_tree").run_demo(ui)
    assert "tidak tersedia" in ui.output_text
    assert "Pohon yang terbentuk" in ui.output_text


def test_fuzzy_demo_handles_invalid_range(make_ui):
    ui = make_ui(["12", "5", "6", "2", "n", "n"])
    get_method_module("fuzzy").run_demo(ui)
    assert "Nilai maksimal" in ui.output_text
    assert "Skor prioritas" in ui.output_text
