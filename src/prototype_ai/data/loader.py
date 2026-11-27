"""Pemuatan dataset lokal untuk aplikasi prototype-ai.

Dataset disimpan di direktori ``datasets/`` pada akar repositori agar mudah
ditelusuri dengan editor teks atau spreadsheet. Modul ini menyediakan satu
titik akses sehingga modul demonstrasi tidak perlu mengetahui lokasi folder.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import sysconfig
from pathlib import Path
from typing import Any

ENV_VAR = "PROTOTYPE_AI_DATASETS"
_PACKAGE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PACKAGE_DIR.parents[2]


def _candidate_roots() -> list[Path]:
    candidates: list[Path] = []
    env = os.environ.get(ENV_VAR)
    if env:
        candidates.append(Path(env).expanduser())

    # Jalankan dari mana pun di dalam repositori: cari folder datasets terdekat.
    here = Path.cwd().resolve()
    for directory in (here, *here.parents):
        candidates.append(directory / "datasets")

    candidates.append(_REPO_ROOT / "datasets")
    # Untuk instalasi non-editable yang menyertakan data di dalam paket.
    candidates.append(_PACKAGE_DIR / "datasets")
    # Data-files dari pyproject.toml dipasang di <prefix>/share/prototype-ai.
    data_prefix = sysconfig.get_path("data")
    if data_prefix:
        candidates.append(Path(data_prefix) / "share" / "prototype-ai" / "datasets")
    candidates.append(Path(sys.prefix) / "share" / "prototype-ai" / "datasets")
    return candidates


def dataset_root() -> Path:
    """Kembalikan folder dataset yang pertama ditemukan."""
    for candidate in _candidate_roots():
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "Folder 'datasets' tidak ditemukan. Jalankan aplikasi dari akar repositori "
        f"atau set variabel lingkungan {ENV_VAR} ke folder dataset."
    )


def dataset_path(relative_path: str) -> Path:
    """Lokasi absolut sebuah berkas dataset, dengan pesan error yang jelas."""
    path = dataset_root() / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")
    return path


def load_csv(relative_path: str) -> list[dict[str, str]]:
    """Baca CSV menjadi daftar baris (dict kolom -> teks)."""
    with dataset_path(relative_path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_json(relative_path: str) -> Any:
    with dataset_path(relative_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def numeric_column(rows: list[dict[str, Any]], name: str) -> list[float]:
    return [float(row[name]) for row in rows]


def numeric_matrix(rows: list[dict[str, Any]], columns: list[str]) -> list[list[float]]:
    return [[float(row[column]) for column in columns] for row in rows]


def labels(rows: list[dict[str, Any]], name: str) -> list[str]:
    return [str(row[name]) for row in rows]


def relative_to_root(path: Path) -> str:
    """Path relatif terhadap folder datasets, untuk ditampilkan di TUI."""
    try:
        return str(path.relative_to(dataset_root()))
    except ValueError:
        return str(path)


def check_datasets() -> list[str]:
    """Periksa seluruh dataset yang terdaftar; dipakai pengujian dan About."""
    from .registry import DATASETS

    problems: list[str] = []
    for meta in DATASETS:
        try:
            path = dataset_path(meta["path"])
        except FileNotFoundError as exc:
            problems.append(str(exc))
            continue
        if not path.is_file() or path.stat().st_size == 0:
            problems.append(f"Dataset kosong: {meta['path']}")
    return problems


if __name__ == "__main__":  # pragma: no cover - bantuan manual
    if not _candidate_roots():
        sys.exit("Tidak ada kandidat folder dataset.")
    print(dataset_root())
