"""Entry point aplikasi prototype-ai."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .cli.display import Display
from .cli.navigation import App


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prototype-ai",
        description=(
            "Katalog proyek dan pustaka pembelajaran Artificial Intelligence berbasis terminal."
        ),
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Tampilkan antarmuka teks polos tanpa warna/tabel Rich.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"prototype-ai {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ui = Display(use_rich=False if args.plain else None)
    try:
        App(ui).run()
    except KeyboardInterrupt:
        ui.blank()
        ui.info("Dihentikan oleh pengguna. Sampai jumpa.")
        return 130
    except EOFError:
        ui.blank()
        ui.info("Input berakhir. Aplikasi keluar dengan aman.")
        return 0
    except Exception as exc:  # jaring pengaman terakhir
        ui.error(f"Terjadi kesalahan tak terduga: {exc}")
        ui.info("Jalankan dengan --plain atau periksa instalasi dependensi.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
