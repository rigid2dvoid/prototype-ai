"""Layar demonstrasi: form parameter + output inline."""

from __future__ import annotations

import asyncio
from typing import ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, Label, Select, Static, Switch, TextArea

from .demo_runner import run_form
from .forms import DemoForm, FieldSpec


class DemoScreen(Screen):
    """Form dinamis untuk satu demonstrasi."""

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("escape", "back", "Kembali"),
        Binding("ctrl+r", "run", "Jalankan"),
    ]

    def __init__(self, form: DemoForm) -> None:
        super().__init__()
        self.form = form

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="demo-layout"):
            with VerticalScroll(id="demo-form-pane"):
                yield Static(self.form.title, id="demo-title")
                yield Static(self.form.description, classes="demo-description")
                for field_spec in self.form.fields:
                    with Vertical(classes="form-field"):
                        yield Label(field_spec.label, classes="field-label")
                        yield self._make_widget(field_spec)
                        if field_spec.help:
                            yield Label(field_spec.help, classes="field-help")
                yield Static("", id="demo-error", classes="demo-error")
            with Vertical(id="demo-output-pane"):
                yield Label("Hasil Demonstrasi", classes="pane-title")
                with VerticalScroll(id="demo-output-scroll"):
                    yield Static(
                        Text(
                            "Isi parameter di panel kiri, lalu tekan tombol Jalankan "
                            "atau Ctrl+R. Output akan muncul di sini.",
                            style="italic",
                        ),
                        id="demo-output",
                    )
                yield Label("", id="demo-status", classes="demo-status")
        with Horizontal(id="demo-actions"):
            yield Button("Jalankan (Ctrl+R)", id="run-demo", variant="primary")
            yield Button("Reset", id="reset-demo")
            yield Button("Kembali (Esc)", id="back-demo")
        yield Footer()

    def _make_widget(self, field_spec: FieldSpec):
        widget_id = f"field-{field_spec.name}"
        if field_spec.kind == "select":
            return Select(
                field_spec.options,
                value=str(field_spec.default),
                allow_blank=False,
                id=widget_id,
            )
        if field_spec.kind == "bool":
            return Switch(value=bool(field_spec.default), id=widget_id)
        if field_spec.multiline:
            return TextArea(
                text=str(field_spec.default),
                id=widget_id,
                soft_wrap=True,
                show_line_numbers=False,
            )
        return Input(value=str(field_spec.default), id=widget_id)

    def _collect(self) -> dict | None:
        values: dict = {}
        for field_spec in self.form.fields:
            widget = self.query_one(f"#field-{field_spec.name}")
            raw: object
            if isinstance(widget, Switch):
                raw = widget.value
            elif isinstance(widget, Select):
                raw = widget.value
                if raw is Select.BLANK:
                    self._error(f"{field_spec.label} belum dipilih.")
                    return None
            elif isinstance(widget, TextArea):
                raw = widget.text
            elif isinstance(widget, Input):
                raw = widget.value
            else:
                raw = ""

            if field_spec.kind == "bool":
                values[field_spec.name] = bool(raw)
                continue
            if field_spec.kind in {"text"}:
                text = str(raw).strip()
                if not text:
                    self._error(f"{field_spec.label} tidak boleh kosong.")
                    return None
                values[field_spec.name] = text
                continue
            if field_spec.kind == "select":
                values[field_spec.name] = str(raw)
                continue

            text = str(raw).strip().replace(",", ".")
            try:
                number = float(text)
            except ValueError:
                self._error(f"{field_spec.label} harus berupa angka.")
                return None
            if field_spec.kind == "int":
                if not number.is_integer():
                    self._error(f"{field_spec.label} harus berupa bilangan bulat.")
                    return None
                number = int(number)
            if field_spec.minimum is not None and number < field_spec.minimum:
                self._error(
                    f"{field_spec.label} minimal {field_spec.minimum:g}."
                )
                return None
            if field_spec.maximum is not None and number > field_spec.maximum:
                self._error(
                    f"{field_spec.label} maksimal {field_spec.maximum:g}."
                )
                return None
            values[field_spec.name] = number
        self._error("")
        return values

    def _error(self, message: str) -> None:
        self.query_one("#demo-error", Static).update(Text(message, style="bold red"))

    async def _run_demo(self) -> None:
        values = self._collect()
        if values is None:
            return
        run_button = self.query_one("#run-demo", Button)
        run_button.disabled = True
        status = self.query_one("#demo-status", Label)
        status.update("Menjalankan demonstrasi...")
        output = self.query_one("#demo-output", Static)
        output.update(Text("Menghitung...", style="italic"))
        try:
            result = await asyncio.to_thread(run_form, self.form, values)
            text = result.output
            if result.leftover_answers:
                text += f"\n\n[catatan] {result.leftover_answers} jawaban form tidak terpakai."
            output.update(result.renderable)
            status.update(f"Selesai. {len(text.splitlines())} baris output.")
        except Exception as exc:  # ditampilkan di layar, bukan mematikan aplikasi
            output.update(Text(f"Demonstrasi gagal: {exc}", style="bold red"))
            status.update("Gagal.")
            self.notify(str(exc), title="Demo gagal", severity="error")
        finally:
            run_button.disabled = False

    def _reset(self) -> None:
        for field_spec in self.form.fields:
            widget = self.query_one(f"#field-{field_spec.name}")
            if isinstance(widget, Select):
                widget.value = str(field_spec.default)
            elif isinstance(widget, Switch):
                widget.value = bool(field_spec.default)
            elif isinstance(widget, TextArea):
                widget.text = str(field_spec.default)
            elif isinstance(widget, Input):
                widget.value = str(field_spec.default)
        self._error("")
        self.query_one("#demo-output", Static).update(
            Text("Form direset. Tekan Jalankan untuk memproses kembali.", style="italic")
        )
        self.query_one("#demo-status", Label).update("")

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "run-demo":
            await self._run_demo()
        elif event.button.id == "reset-demo":
            self._reset()
        elif event.button.id == "back-demo":
            self.app.pop_screen()

    def action_back(self) -> None:
        self.app.pop_screen()

    def action_run(self) -> None:
        self.run_worker(self._run_demo(), exclusive=True)
