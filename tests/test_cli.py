"""Pengujian navigasi CLI dan entry point."""

from __future__ import annotations

import pytest

from prototype_ai.cli.navigation import App
from prototype_ai.main import main


def test_main_menu_invalid_then_exit(make_ui):
    ui = make_ui(["99", "0"])
    App(ui).run()
    assert "tidak tersedia" in ui.output_text
    assert "Terima kasih" in ui.output_text


def test_project_catalog_and_detail_pages(make_ui):
    answers = ["1", "1", "4", "", "6", "", "0", "0", "0"]
    ui = make_ui(answers)
    App(ui).run()
    text = ui.output_text
    assert "student performance analyzer" in text.lower()
    assert "hubungan antar metode" in text.lower()
    assert "dataset proyek" in text.lower()
    assert "datasets/education/student_performance.csv" in text


def test_project_catalog_invalid_choice_recovers(make_ui):
    ui = make_ui(["1", "99", "0", "0"])
    App(ui).run()
    assert "tidak tersedia" in ui.output_text
    assert "Terima kasih" in ui.output_text


def test_method_library_sections(make_ui):
    answers = [
        "2", "1",  # perpustakaan, supervised
        "1", "",   # pengertian
        "2", "",   # istilah
        "3", "",   # cara kerja
        "4", "",   # tradeoff
        "5", "",   # internal
        "0", "0", "0",
    ]
    ui = make_ui(answers)
    App(ui).run()
    text = ui.output_text
    assert "Pengertian dan Intuisi" in text
    assert "Istilah penting" in text
    assert "Cara kerja bertahap" in text
    assert "Kelebihan" in text
    assert "Proses Internal Algoritma" in text


def test_dataset_explorer(make_ui):
    ui = make_ui(["3", "1", "", "0", "0"])
    App(ui).run()
    text = ui.output_text
    assert "dataset explorer" in text.lower()
    assert "contoh data" in text.lower()
    assert "datasets/education/student_performance.csv" in text


def test_about_page_checks_integrity(make_ui):
    ui = make_ui(["4", "", "0"])
    App(ui).run()
    text = ui.output_text
    assert "about prototype-ai" in text.lower()
    assert "pemeriksaan integritas" in text.lower()
    assert "konsisten" in text


def test_method_demo_through_navigation(make_ui):
    answers = [
        "2", "1", "6",  # perpustakaan -> supervised -> demo
        "1", "", "", "",  # klasifikasi: test size, lr, epoch
        "", "", "",       # tiga fitur sampel
        "n",               # tidak mengulang demo
        "",                # pause setelah demo
        "0", "0", "0",    # kembali
    ]
    ui = make_ui(answers)
    App(ui).run()
    text = ui.output_text
    assert "demo: supervised learning" in text.lower()
    assert "confusion matrix" in text.lower()
    assert "Terima kasih" in text


def test_project_demo_through_navigation(make_ui):
    answers = [
        "1", "1", "5",  # proyek 1 -> demo
        "", "", "",      # profil sampel
        "",              # pause
        "0", "0", "0",
    ]
    ui = make_ui(answers)
    App(ui).run()
    text = ui.output_text
    assert "Student Performance Analyzer: data" in text
    assert "Regresi logistik" in text
    assert "Terima kasih" in text


def test_project_method_page_can_open_library(make_ui):
    answers = [
        "1", "1", "1",  # proyek -> metode 1
        "1",            # buka materi umum
        "0",            # keluar dari materi
        "0",            # keluar dari halaman metode proyek
        "0", "0", "0",
    ]
    ui = make_ui(answers)
    App(ui).run()
    text = ui.output_text
    assert "mengapa metode ini dipilih" in text.lower()
    assert "ai method library" in text.lower()
    assert "Supervised Learning" in text


def test_main_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "prototype-ai" in capsys.readouterr().out


def test_main_plain_exit(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt="": "0")
    assert main(["--plain"]) == 0


def test_main_handles_eof(monkeypatch):
    def raise_eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)
    assert main(["--plain"]) == 0
