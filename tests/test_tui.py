"""Pengujian TUI Textual dengan Pilot."""

from __future__ import annotations

import io

from rich.console import Console

from prototype_ai.tui.app import PrototypeAIApp


def _render(widget) -> str:
    buffer = io.StringIO()
    Console(file=buffer, width=140, force_terminal=False).print(widget.content)
    return buffer.getvalue()


async def _wait_for_demo(pilot, app, attempts: int = 80) -> None:
    for _ in range(attempts):
        await pilot.pause(0.05)
        if not app.screen.query_one("#run-demo").disabled:
            return
    raise AssertionError("Demo tidak selesai dalam batas waktu pengujian")


async def test_home_and_sidebar_navigation():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        assert app.screen.query_one("#content").current == "view-home"
        await pilot.press("down", "enter")
        await pilot.pause()
        assert app.screen.query_one("#content").current == "view-projects"
        assert app.screen.query_one("#project-list").index >= 0


async def test_project_detail_and_demo_run():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()
        await pilot.click("#project-1")
        await pilot.pause()
        assert app.screen.query_one("#view-projects").current_project["id"] == "student-performance"
        app.screen.query_one("#project-tabs").active = "project-tab-demo"
        await pilot.pause()
        await pilot.click("#open-project-demo")
        await pilot.pause()
        assert type(app.screen).__name__ == "DemoScreen"
        await pilot.click("#run-demo")
        await _wait_for_demo(pilot, app)
        output = _render(app.screen.query_one("#demo-output"))
        assert "Student Performance Analyzer: data" in output
        assert "Regresi logistik" in output


async def test_method_content_and_demo_run():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("down", "down", "enter")
        await pilot.pause()
        await pilot.click("#method-nlp")
        await pilot.pause()
        app.screen.query_one("#method-tabs").active = "method-tab-demo"
        await pilot.pause()
        assert app.screen.query_one("#open-method-nlp").display
        await pilot.click("#open-method-nlp")
        await pilot.pause()
        await pilot.click("#run-demo")
        await _wait_for_demo(pilot, app)
        output = _render(app.screen.query_one("#demo-output"))
        assert "Preprocessing" in output
        assert "Prediksi sentimen" in output


async def test_project_search_filters_list():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()
        search = app.screen.query_one("#project-search")
        search.value = "adaptive"
        await pilot.pause()
        assert app.screen.query_one("#view-projects").current_project["id"] == "adaptive-learning"


async def test_dataset_explorer():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("down", "down", "down", "enter")
        await pilot.pause()
        await pilot.click("#dataset-student_performance")
        await pilot.pause()
        title = str(app.screen.query_one("#dataset-title").content)
        detail = _render(app.screen.query_one("#dataset-detail"))
        assert "Performa Mahasiswa" in title
        assert "study_hours" in detail
        assert "Jumlah baris" in detail


async def test_invalid_form_input_is_reported():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("down", "down", "enter")
        await pilot.pause()
        await pilot.click("#method-supervised")
        await pilot.pause()
        app.screen.query_one("#method-tabs").active = "method-tab-demo"
        await pilot.pause()
        await pilot.click("#open-method-supervised-classification")
        await pilot.pause()
        epochs = app.screen.query_one("#field-epochs")
        epochs.value = "bukan angka"
        await pilot.click("#run-demo")
        await pilot.pause()
        error = str(app.screen.query_one("#demo-error").content)
        assert "harus berupa angka" in error
        assert not app.screen.query_one("#run-demo").disabled


async def test_form_reset_and_back():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("down", "down", "enter")
        await pilot.pause()
        await pilot.click("#method-supervised")
        await pilot.pause()
        app.screen.query_one("#method-tabs").active = "method-tab-demo"
        await pilot.pause()
        await pilot.click("#open-method-supervised-classification")
        await pilot.pause()
        field = app.screen.query_one("#field-study_hours")
        field.value = "9"
        await pilot.click("#reset-demo")
        await pilot.pause()
        assert app.screen.query_one("#field-study_hours").value == "4.5"
        await pilot.press("escape")
        await pilot.pause()
        assert type(app.screen).__name__ == "MainScreen"


async def test_help_and_theme():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("question_mark")
        await pilot.pause()
        assert type(app.screen).__name__ == "HelpScreen"
        await pilot.press("escape")
        await pilot.pause()
        assert type(app.screen).__name__ == "MainScreen"
        await pilot.press("t")
        await pilot.pause()
        assert app.theme in {"textual-light", "textual-dark"}


async def test_search_shortcut_focuses_active_list():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()
        await pilot.press("slash")
        await pilot.pause()
        assert app.focused is not None
        assert app.focused.id == "project-search"


async def test_method_demo_buttons_are_filtered():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("down", "down", "enter")
        await pilot.pause()
        await pilot.click("#method-supervised")
        await pilot.pause()
        app.screen.query_one("#method-tabs").active = "method-tab-demo"
        await pilot.pause()
        assert app.screen.query_one("#open-method-supervised-classification").display
        assert app.screen.query_one("#open-method-supervised-regression").display
        assert not app.screen.query_one("#open-method-decision-tree").display


async def test_select_based_project_demo():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()
        await pilot.click("#project-2")
        await pilot.pause()
        app.screen.query_one("#project-tabs").active = "project-tab-demo"
        await pilot.pause()
        await pilot.click("#open-project-demo")
        await pilot.pause()
        from textual.widgets import Select

        difficulty = app.screen.query_one("#field-difficulty", Select)
        difficulty.value = "3"
        await pilot.click("#run-demo")
        await _wait_for_demo(pilot, app)
        output = _render(app.screen.query_one("#demo-output"))
        assert "Adaptive Learning System" in output
        assert "Rekomendasi fuzzy" in output


async def test_about_screen_checks_integrity():
    app = PrototypeAIApp()
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()
        await pilot.press("down", "down", "down", "down", "enter")
        await pilot.pause()
        content = _render(app.screen.query_one("#about-content"))
        assert "Prototype-AI" in content
        assert "Pemeriksaan Integritas" in content
        assert "Tidak ada masalah" in content
