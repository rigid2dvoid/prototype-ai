"""Fixture bersama untuk pengujian CLI dan demonstrasi."""

from __future__ import annotations

import io

import pytest

from prototype_ai.cli.display import Display


class ScriptedDisplay(Display):
    """Display dengan input antrean dan output StringIO.

    Jika antrean habis, ``EOFError`` dilempar agar pengujian gagal cepat
    daripada menggantung menunggu input.
    """

    def __init__(self, answers: list[str] | None = None) -> None:
        self.answers = list(answers or [])
        self.stream = io.StringIO()
        super().__init__(
            input_func=self._next_input,
            output=self.stream,
            use_rich=False,
        )

    def _next_input(self, prompt: str) -> str:
        if not self.answers:
            raise EOFError(f"Input pengujian habis saat diminta: {prompt}")
        return self.answers.pop(0)

    @property
    def output_text(self) -> str:
        return self.stream.getvalue()


@pytest.fixture
def make_ui():
    def factory(answers: list[str] | None = None) -> ScriptedDisplay:
        return ScriptedDisplay(answers)

    return factory
