"""Menjalankan demo lama dengan input dari form TUI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..methods import get_method_module
from ..projects import get_project_module
from .capture import RichCaptureDisplay
from .forms import DemoForm, get_form


@dataclass
class DemoRunResult:
    output: str
    leftover_answers: int
    renderable: Any


def run_form(form: DemoForm, values: dict) -> DemoRunResult:
    answers = form.build_answers(values)
    capture = RichCaptureDisplay(answers)
    if form.target_kind == "method":
        get_method_module(form.target_id).run_demo(capture)
    else:
        get_project_module(form.target_id).run_demo(capture)
    return DemoRunResult(
        output=capture.output_text.rstrip(),
        leftover_answers=len(capture.answers),
        renderable=capture.renderable,
    )


def run_form_id(form_id: str, values: dict) -> DemoRunResult:
    return run_form(get_form(form_id), values)
