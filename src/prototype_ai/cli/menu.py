"""Fungsi tampilan menu dan halaman informasi."""

from __future__ import annotations

from typing import Any

from ..catalog.methods import all_methods
from ..catalog.projects import projects_by_category
from ..data.loader import dataset_path, load_csv
from ..data.registry import datasets_by_category
from ..methods import get_method_module


def main_menu(ui) -> int:
    ui.title("Prototype-AI", "AI Project Explorer & Learning Library")
    ui.text(
        "Selamat datang! Jelajahi contoh proyek AI, pelajari metode yang dipakai, "
        "dan jalankan demonstrasi interaktif untuk melihat cara kerja algoritmanya."
    )
    return ui.menu(
        [
            (1, "Project Catalog"),
            (2, "AI Method Library"),
            (3, "Dataset Explorer"),
            (4, "About"),
            (0, "Exit"),
        ],
        "Pilih menu",
    )


def project_catalog_menu(ui) -> int:
    ui.title("Project Catalog", "Dua belas contoh proyek pendidikan dan produktivitas")
    groups: list[tuple[str, list[tuple[int, str]]]] = []
    for category, projects in projects_by_category().items():
        groups.append(
            (
                category,
                [(project["number"], project["name"]) for project in projects],
            )
        )
    groups.append(("Navigasi", [(0, "Kembali ke menu utama")]))
    return ui.menu_groups(groups, "Pilih proyek")


def project_detail(ui, project: dict) -> None:
    ui.title(project["name"], f"Proyek {project['number']} - {project['category']}")
    ui.kv(
        [
            ("Kategori", project["category"]),
            ("Ringkasan", project["summary"]),
            ("Dataset", f"datasets/{project['data']['dataset']}"),
        ]
    )
    ui.section("Permasalahan")
    ui.text(project["problem"])
    ui.section("Tujuan")
    ui.text(project["goal"])
    ui.section("Skenario dan Gambaran Data")
    ui.text(project["scenario"])
    data = project["data"]
    ui.kv(
        [
            ("Isi data", data["description"]),
            ("Kolom", data["columns"]),
            ("Keterbatasan", data["limitations"]),
        ]
    )
    ui.section("Input yang Dibutuhkan")
    ui.bullet(project["input"])
    ui.section("Output yang Dihasilkan")
    ui.bullet(project["output"])
    ui.section("Metode yang Digunakan")
    for index, method in enumerate(project["methods"], start=1):
        entry = next(item for item in all_methods() if item["id"] == method["id"])
        ui.text(f"  [{index}] {entry['name']}")
    ui.text(
        "Pilih nomor metode untuk melihat alasan dan peran spesifiknya di proyek ini."
    )


def project_menu(ui) -> int:
    return ui.menu(
        [
            (1, "Lihat metode 1"),
            (2, "Lihat metode 2"),
            (3, "Lihat metode 3"),
            (4, "Hubungan Antar Metode"),
            (5, "Jalankan Demonstrasi"),
            (6, "Lihat Dataset"),
            (0, "Kembali"),
        ],
        "Pilih menu",
    )


def project_method_detail(ui, project: dict, index: int) -> None:
    method = project["methods"][index]
    entry = next(item for item in all_methods() if item["id"] == method["id"])
    relation_lines = [
        relationship["title"] for relationship in project["relationships"]
    ]
    ui.title(entry["name"], f"Peran dalam {project['name']}")
    ui.section("Mengapa metode ini dipilih")
    ui.text(method["reason"])
    ui.section("Peran dalam proyek")
    ui.text(method["role"])
    ui.section("Keterkaitan dengan metode lain")
    ui.text(
        "Hubungan lengkap tersedia pada menu 'Hubungan Antar Metode'. Ringkasnya, metode ini "
        "terhubung dengan topik berikut:"
    )
    ui.bullet(relation_lines)
    ui.info(
        "Alasan dan peran di atas bersifat proyek-spesifik. Materi umum metode dapat dibuka "
        "dari menu AI Method Library."
    )


def project_relationships(ui, project: dict) -> None:
    ui.title("Hubungan Antar Metode", project["name"])
    for index, relationship in enumerate(project["relationships"], start=1):
        ui.section(f"{index}. {relationship['title']}")
        ui.text(relationship["description"])
    ui.info(
        "Hubungan di atas menjelaskan pembagian tugas secara teknis. Tidak semua metode harus "
        "menjadi satu pipeline berurutan."
    )


def project_dataset(ui, project: dict) -> None:
    relative = project["data"]["dataset"]
    rows = load_csv(relative)
    ui.title("Dataset Proyek", project["name"])
    ui.kv(
        [
            ("Path", f"datasets/{relative}"),
            ("Lokasi absolut", str(dataset_path(relative))),
            ("Jumlah baris", str(len(rows))),
            ("Deskripsi", project["data"]["description"]),
            ("Kolom", project["data"]["columns"]),
        ]
    )
    ui.section("Contoh data")
    columns = list(rows[0].keys()) if rows else []
    ui.table(columns, [[row[column] for column in columns] for row in rows[:10]])
    if len(rows) > 10:
        ui.info(f"Menampilkan 10 dari {len(rows)} baris. Buka file untuk melihat seluruh data.")


def method_library_menu(ui) -> int:
    ui.title("AI Method Library", "Tujuh materi pembelajaran yang dapat dibuka mandiri")
    ui.text(
        "Setiap materi memiliki struktur yang sama: pengertian, istilah, cara kerja, contoh, "
        "kelebihan/keterbatasan, kapan digunakan, proses internal, dan demonstrasi interaktif."
    )
    options = [
        (index + 1, method["name"]) for index, method in enumerate(all_methods())
    ]
    options.append((0, "Kembali"))
    return ui.menu(options, "Pilih materi")


def method_home(ui, method_id: str) -> None:
    module = get_method_module(method_id)
    ui.title(module.NAME, "AI Method Library")
    ui.text(module.SUMMARY)
    ui.text(module.CONTENT["tagline"])
    ui.section("Isi materi")
    ui.bullet(
        [
            "Pengertian dan intuisi dasar",
            "Permasalahan, istilah penting, dan cara kerja bertahap",
            "Contoh sederhana beserta input/output",
            "Kelebihan, keterbatasan, dan kapan metode cocok digunakan",
            "Penjelasan proses internal algoritma",
            "Demonstrasi interaktif dengan dataset kecil",
        ]
    )


def method_menu(ui) -> int:
    return ui.menu(
        [
            (1, "Pengertian dan Intuisi"),
            (2, "Permasalahan dan Istilah Penting"),
            (3, "Cara Kerja dan Contoh"),
            (4, "Kelebihan, Keterbatasan, Kapan Digunakan"),
            (5, "Proses Internal Algoritma"),
            (6, "Jalankan Demonstrasi Interaktif"),
            (0, "Kembali"),
        ],
        "Pilih bagian",
    )


def method_definition(ui, method_id: str) -> None:
    content = get_method_module(method_id).CONTENT
    ui.title("Pengertian dan Intuisi", get_method_module(method_id).NAME)
    ui.section("Pengertian")
    for paragraph in content["definition"]:
        ui.text(paragraph)
        ui.blank()
    ui.section("Intuisi")
    for paragraph in content["intuition"]:
        ui.text(paragraph)
        ui.blank()


def method_problems_terms(ui, method_id: str) -> None:
    content = get_method_module(method_id).CONTENT
    ui.title("Permasalahan dan Istilah", get_method_module(method_id).NAME)
    ui.section("Permasalahan yang dapat diselesaikan")
    ui.bullet(content["problems"])
    ui.section("Istilah penting")
    ui.table(
        ["Istilah", "Penjelasan"],
        [[term, explanation] for term, explanation in content["terms"]],
    )


def method_how_example(ui, method_id: str) -> None:
    content = get_method_module(method_id).CONTENT
    ui.title("Cara Kerja dan Contoh", get_method_module(method_id).NAME)
    ui.section("Cara kerja bertahap")
    for title, explanation in content["steps"]:
        ui.section(title)
        ui.text(explanation)
    example = content["example"]
    ui.section("Contoh sederhana")
    ui.kv(
        [
            ("Skenario", example["scenario"]),
            ("Input", example["input"]),
            ("Output", example["output"]),
        ]
    )
    ui.section("Penelusuran proses")
    ui.bullet(example["walkthrough"])


def method_tradeoffs(ui, method_id: str) -> None:
    content = get_method_module(method_id).CONTENT
    ui.title("Kelebihan, Keterbatasan, Kapan Digunakan", get_method_module(method_id).NAME)
    ui.section("Kelebihan")
    ui.bullet(content["pros"])
    ui.section("Keterbatasan")
    ui.bullet(content["cons"])
    ui.section("Cocok digunakan ketika")
    ui.bullet(content["when_fit"])
    ui.section("Kurang cocok ketika")
    ui.bullet(content["when_not_fit"])


def method_internal(ui, method_id: str) -> None:
    content = get_method_module(method_id).CONTENT
    ui.title("Proses Internal Algoritma", get_method_module(method_id).NAME)
    ui.text(
        "Bagian ini menjelaskan mekanisme di balik layar. Angka dan rumus ditampilkan agar "
        "Anda dapat memverifikasi sendiri pada demonstrasi."
    )
    for paragraph in content["internal"]:
        ui.text(paragraph)
        ui.blank()


def dataset_explorer_menu(ui) -> int:
    ui.title("Dataset Explorer", "Dataset yang dapat ditelusuri di folder datasets/")
    groups: list[tuple[str, list[tuple[int, str]]]] = []
    number = 1
    for category, datasets in datasets_by_category().items():
        options = []
        for dataset in datasets:
            options.append((number, f"{dataset['title']} ({dataset['path']})"))
            number += 1
        groups.append((category, options))
    groups.append(("Navigasi", [(0, "Kembali ke menu utama")]))
    return ui.menu_groups(groups, "Pilih dataset")


def dataset_number_map() -> dict[int, dict[str, Any]]:
    mapping: dict[int, dict[str, Any]] = {}
    number = 1
    for datasets in datasets_by_category().values():
        for dataset in datasets:
            mapping[number] = dataset
            number += 1
    return mapping


def dataset_detail(ui, dataset: dict[str, Any]) -> None:
    rows = load_csv(dataset["path"])
    ui.title(dataset["title"], dataset["category"])
    ui.kv(
        [
            ("Path", f"datasets/{dataset['path']}"),
            ("Lokasi absolut", str(dataset_path(dataset["path"]))),
            ("Jumlah baris", str(len(rows))),
            ("Deskripsi", dataset["description"]),
        ]
    )
    ui.section("Kolom")
    ui.table(
        ["Kolom", "Keterangan"],
        [[name, description] for name, description in dataset["columns"]],
    )
    ui.section("Contoh data")
    columns = list(rows[0].keys()) if rows else []
    ui.table(columns, [[row[column] for column in columns] for row in rows[:8]])
    if len(rows) > 8:
        ui.info(f"Menampilkan 8 dari {len(rows)} baris.")
    ui.section("Dipakai oleh")
    ui.bullet(dataset["used_by"])
    ui.info(
        "Buka file CSV/JSON langsung di folder datasets/ untuk menelusuri seluruh isi. "
        "Dataset bersifat sintetis dan hanya untuk pembelajaran."
    )


def about(ui, version: str, checks: dict[str, list[str]] | None = None) -> None:
    ui.title("About Prototype-AI", f"Versi {version}")
    ui.text(
        "Prototype-AI adalah platform pembelajaran berbasis terminal. Aplikasi ini bukan satu "
        "sistem AI produksi dan bukan dua belas aplikasi terpisah. Isinya adalah katalog ide "
        "proyek, pustaka metode, dan demonstrasi kecil untuk memahami cara kerja algoritma."
    )
    ui.section("Bagian utama")
    ui.bullet(
        [
            "Project Catalog: 12 contoh proyek pendidikan dan produktivitas.",
            "AI Method Library: 7 materi metode yang dapat dibuka mandiri.",
            "Dataset Explorer: penelusuran dataset sintetis di folder datasets/.",
            "Demonstrasi interaktif yang menampilkan proses internal, bukan hanya hasil akhir.",
        ]
    )
    ui.section("Teknologi")
    ui.bullet(
        [
            "Python 3 sebagai bahasa utama.",
            "NumPy untuk operasi numerik dan implementasi algoritma.",
            "Rich untuk tampilan terminal (opsional, ada fallback teks polos).",
            "Pytest untuk pengujian.",
            "Scikit-learn/Pandas dapat dipasang sebagai dependensi pembanding opsional, tetapi bukan syarat.",
        ]
    )
    ui.section("Menjalankan")
    ui.bullet(
        [
            "Dari repositori: python -m prototype_ai",
            "Setelah instalasi: prototype-ai",
            "Pengujian: pytest",
        ]
    )
    if checks:
        ui.section("Pemeriksaan integritas")
        problems = checks.get("problems", [])
        if problems:
            ui.warning(f"Ditemukan {len(problems)} masalah:")
            ui.bullet(problems[:10])
        else:
            ui.success(
                f"Katalog {checks.get('projects', '?')} proyek, {checks.get('methods', '?')} metode, "
                f"dan {checks.get('datasets', '?')} dataset konsisten."
            )
    ui.section("Prinsip")
    ui.text(
        "Prioritas aplikasi adalah kualitas materi dan demonstrasi. Library boleh dipakai untuk "
        "perbandingan, tetapi proses algoritma utama ditulis eksplisit agar dapat dipelajari."
    )
