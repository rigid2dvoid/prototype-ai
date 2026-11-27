"""Lapisan tampilan untuk capture output demo.

Demo menggunakan kelas ``Display`` untuk menghasilkan output teks dan tabel.
Di TUI, input diarahkan ke jawaban form dan output ditangkap sebagai kumpulan
renderable Rich agar dapat ditampilkan berwarna di panel hasil.
"""

from __future__ import annotations

import shutil
import sys
import textwrap
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

WIDTH = 78


class Display:
    """Penghasil output demo dengan fallback teks polos."""

    def __init__(
        self,
        input_func: Callable[[str], str] | None = None,
        output: Any = None,
        use_rich: bool | None = None,
        width: int | None = None,
    ) -> None:
        self.input_func = input_func if input_func is not None else input
        self.output = output if output is not None else sys.stdout
        self.width = width or min(shutil.get_terminal_size((WIDTH, 24)).columns, WIDTH)
        self.use_rich = False
        self.console = None

    # ------------------------------------------------------------------ output
    def _print(self, text: str = "") -> None:
        print(text, file=self.output)

    def _styled(self, text: str, style: str) -> None:
        self._print(text)

    def title(self, text: str, subtitle: str | None = None) -> None:
        self._print("=" * self.width)
        self._styled(text.upper().center(self.width), "bold cyan")
        if subtitle:
            self._print(subtitle.center(self.width))
        self._print("=" * self.width)

    def section(self, text: str) -> None:
        self._print("")
        self._styled(f"-- {text} " + "-" * max(0, self.width - len(text) - 4), "bold")

    def text(self, text: str = "") -> None:
        if not text:
            self._print("")
            return
        for paragraph in str(text).splitlines():
            if not paragraph:
                self._print("")
                continue
            for line in textwrap.wrap(
                paragraph, width=self.width, break_long_words=False, break_on_hyphens=False
            ):
                self._print(line)

    def bullet(self, items: Iterable[str]) -> None:
        for item in items:
            for index, line in enumerate(
                textwrap.wrap(
                    str(item),
                    width=max(20, self.width - 4),
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            ):
                self._print(("  - " if index == 0 else "    ") + line)

    def numbered(self, items: Iterable[str]) -> None:
        for number, item in enumerate(items, start=1):
            lines = textwrap.wrap(
                str(item),
                width=max(20, self.width - 6),
                break_long_words=False,
                break_on_hyphens=False,
            )
            for index, line in enumerate(lines):
                prefix = f"  {number}. " if index == 0 else " " * 5
                self._print(prefix + line)

    def kv(self, pairs: Sequence[tuple[str, str]]) -> None:
        if not pairs:
            return
        key_width = max(len(str(key)) for key, _ in pairs)
        for key, value in pairs:
            label = f"{key:<{key_width}}"
            lines = textwrap.wrap(
                str(value),
                width=max(20, self.width - key_width - 4),
                break_long_words=False,
                break_on_hyphens=False,
            )
            if not lines:
                lines = [""]
            self._print(f"  {label} : {lines[0]}")
            for line in lines[1:]:
                self._print(f"  {' ' * key_width}   {line}")

    def table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[Any]],
        title: str | None = None,
    ) -> None:
        if not headers:
            return
        if title:
            self._print(title)
        str_rows = [[str(cell) for cell in row] for row in rows]
        widths = [len(str(header)) for header in headers]
        for row in str_rows:
            for index, cell in enumerate(row):
                if index < len(widths):
                    widths[index] = min(28, max(widths[index], len(cell)))
        header_line = "  ".join(
            str(header)[: widths[index]].ljust(widths[index])
            for index, header in enumerate(headers)
        )
        self._print(header_line)
        self._print("  ".join("-" * width for width in widths))
        for row in str_rows:
            cells = []
            for index, value in enumerate(row[: len(widths)]):
                text = value if len(value) <= widths[index] else value[: widths[index] - 3] + "..."
                cells.append(text.ljust(widths[index]))
            self._print("  ".join(cells))

    def bar(self, label: str, value: float, maximum: float = 100.0, width: int = 24) -> None:
        maximum = maximum or 1.0
        ratio = max(0.0, min(1.0, value / maximum))
        filled = int(round(ratio * width))
        self._print(f"  {label:<28} [{'#' * filled}{'.' * (width - filled)}] {value:6.2f}")

    def info(self, text: str) -> None:
        self._styled(f"[i] {text}", "cyan")

    def success(self, text: str) -> None:
        self._styled(f"[ok] {text}", "green")

    def warning(self, text: str) -> None:
        self._styled(f"[!] {text}", "yellow")

    def error(self, text: str) -> None:
        self._styled(f"[x] {text}", "red")

    def blank(self) -> None:
        self._print("")

    def rule(self) -> None:
        self._print("-" * self.width)

    def code(self, text: str) -> None:
        self._print("  " + "\n  ".join(str(text).splitlines()))

    # ------------------------------------------------------------------- input
    def ask(self, prompt: str, default: str | None = None) -> str:
        suffix = f" [{default}]" if default not in (None, "") else ""
        raw = self.input_func(f"{prompt}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        return raw

    def ask_int(
        self,
        prompt: str,
        minimum: int | None = None,
        maximum: int | None = None,
        default: int | None = None,
    ) -> int:
        while True:
            raw = self.ask(prompt, str(default) if default is not None else None)
            try:
                value = int(raw)
            except (TypeError, ValueError):
                self.warning("Masukkan bilangan bulat yang valid.")
                continue
            if minimum is not None and value < minimum:
                self.warning(f"Nilai minimal adalah {minimum}.")
                continue
            if maximum is not None and value > maximum:
                self.warning(f"Nilai maksimal adalah {maximum}.")
                continue
            return value

    def ask_float(
        self,
        prompt: str,
        minimum: float | None = None,
        maximum: float | None = None,
        default: float | None = None,
    ) -> float:
        while True:
            raw = self.ask(prompt, str(default) if default is not None else None)
            try:
                value = float(raw.replace(",", "."))
            except (TypeError, ValueError):
                self.warning("Masukkan bilangan yang valid (contoh: 4.5).")
                continue
            if minimum is not None and value < minimum:
                self.warning(f"Nilai minimal adalah {minimum}.")
                continue
            if maximum is not None and value > maximum:
                self.warning(f"Nilai maksimal adalah {maximum}.")
                continue
            return value

    def ask_yes_no(self, prompt: str, default: bool = False) -> bool:
        default_text = "y" if default else "n"
        while True:
            raw = self.ask(f"{prompt} (y/n)", default_text).lower()
            if raw in {"y", "ya", "yes", "1", "benar"}:
                return True
            if raw in {"n", "no", "tidak", "0", "salah"}:
                return False
            self.warning("Jawab dengan 'y' atau 'n'.")

    def menu(self, options: Sequence[tuple[int, str]], prompt: str = "Pilih menu") -> int:
        valid = []
        self.blank()
        for number, label in options:
            valid.append(number)
            self._print(f"  [{number}] {label}")
        self.blank()
        while True:
            value = self.ask_int(prompt)
            if value in valid:
                return value
            self.warning(f"Pilihan {value} tidak tersedia. Pilih salah satu nomor menu.")

    def pause(self, message: str = "Tekan Enter untuk melanjutkan") -> None:
        self.input_func(f"\n{message}... ")


class RichCaptureDisplay(Display):
    """Display yang mencatat output sebagai renderable Rich berwarna."""

    def __init__(self, answers: list[str], width: int = 100) -> None:
        super().__init__(input_func=self._next_input, width=width)
        self.answers = list(answers)
        self.blocks: list[Any] = []
        self.plain_stream: list[str] = []
        self._console = Console(
            file=self,
            width=width,
            force_terminal=False,
            color_system=None,
        )

    def _next_input(self, prompt: str) -> str:
        if not self.answers:
            raise EOFError(f"Form demo tidak menyediakan jawaban untuk: {prompt}")
        return self.answers.pop(0)

    def write(self, text: str) -> int:
        self.plain_stream.append(text)
        return len(text)

    def flush(self) -> None:
        return None

    @property
    def output_text(self) -> str:
        return "".join(self.plain_stream)

    @property
    def renderable(self) -> Group:
        return Group(*self.blocks)

    def _print(self, text: str = "") -> None:
        self.blocks.append(Text(text))
        self.plain_stream.append(text + "\n")

    def _styled(self, text: str, style: str) -> None:
        self.blocks.append(Text(text, style=style))
        self.plain_stream.append(text + "\n")

    def table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[Any]],
        title: str | None = None,
    ) -> None:
        if not headers:
            return
        table = Table(
            title=title,
            box=box.SIMPLE_HEAD,
            expand=False,
            header_style="bold cyan",
            title_style="bold",
        )
        for header in headers:
            table.add_column(str(header), overflow="fold")
        for row in rows:
            table.add_row(*[str(cell) for cell in row])
        self.blocks.append(table)
        self._console.print(table)
        self.plain_stream.append("\n")
