"""Lapisan tampilan CLI.

Seluruh interaksi dengan pengguna dilewatkan melalui kelas ``Display``. Dengan
demikian logika navigasi dan demonstrasi dapat diuji memakai input tiruan tanpa
memanggil terminal sungguhan.
"""

from __future__ import annotations

import shutil
import sys
import textwrap
from collections.abc import Callable, Iterable, Sequence
from typing import Any

try:  # Rich bersifat opsional agar aplikasi tetap berjalan di lingkungan minimal.
    from rich import box as rich_box
    from rich.console import Console
    from rich.table import Table

    _RICH_AVAILABLE = True
except Exception:  # pragma: no cover - hanya terjadi bila rich tidak terpasang
    _RICH_AVAILABLE = False


WIDTH = 78


class Display:
    """Tampilan terminal dengan fallback teks polos."""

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
        if use_rich is None:
            use_rich = _RICH_AVAILABLE and bool(
                getattr(self.output, "isatty", lambda: False)()
            )
        self.use_rich = bool(use_rich and _RICH_AVAILABLE)
        self.console = (
            Console(file=self.output, markup=False, highlight=False, width=self.width)
            if self.use_rich
            else None
        )

    # ------------------------------------------------------------------ output
    def _print(self, text: str = "") -> None:
        print(text, file=self.output)

    def _styled(self, text: str, style: str) -> None:
        if self.console:
            self.console.print(text, style=style)
        else:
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
        """Tampilkan teks; baris panjang dibungkus agar nyaman dibaca."""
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
        if self.console:
            table = Table(title=title, box=rich_box.SIMPLE_HEAD, show_lines=False)
            for header in headers:
                table.add_column(str(header), overflow="fold")
            for row in rows:
                table.add_row(*[str(cell) for cell in row])
            self.console.print(table)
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

    def menu_groups(
        self,
        groups: Sequence[tuple[str, Sequence[tuple[int, str]]]],
        prompt: str = "Pilih menu",
    ) -> int:
        """Menu dengan judul kelompok, misalnya kategori proyek atau dataset."""
        valid = []
        for title, options in groups:
            self.section(title)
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
