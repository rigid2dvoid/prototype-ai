"""Entry point aplikasi TUI prototype-ai."""

from __future__ import annotations

import argparse

from . import __version__
from .tui.app import PrototypeAIApp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prototype-ai",
        description="Katalog proyek dan pustaka pembelajaran AI berbasis TUI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"prototype-ai {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    try:
        PrototypeAIApp().run()
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
