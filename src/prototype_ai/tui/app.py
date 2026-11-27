"""Aplikasi Textual untuk prototype-ai."""

from __future__ import annotations

from textual.app import App

from .views import MainScreen


class PrototypeAIApp(App):
    """TUI utama: katalog proyek, pustaka metode, dataset, dan demo."""

    CSS_PATH = "styles.tcss"
    TITLE = "Prototype-AI"
    SUB_TITLE = "AI Project Explorer & Learning Library"
    ENABLE_COMMAND_PALETTE = True

    def on_mount(self) -> None:
        self.push_screen(MainScreen())


def run() -> None:
    PrototypeAIApp().run()
