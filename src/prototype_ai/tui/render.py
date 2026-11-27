"""Renderable Rich untuk layar TUI.

Semua konten tetap berasal dari katalog, materi metode, dan dataset yang sudah
ada. Modul ini hanya mengubahnya menjadi teks/tabel yang cocok untuk ``Static``.
"""

from __future__ import annotations

from rich import box
from rich.console import Group
from rich.table import Table
from rich.text import Text

from .. import __version__
from ..catalog.methods import all_methods
from ..catalog.projects import all_projects
from ..data.loader import dataset_path, load_csv
from ..data.registry import all_datasets
from ..methods import get_method_module


def heading(text: str, level: int = 1) -> Text:
    style = "bold cyan" if level == 1 else "bold"
    return Text(text, style=style)


def body(text: str) -> Text:
    return Text(text)


def bullets(items: list[str] | tuple[str, ...]) -> Text:
    output = Text()
    for index, item in enumerate(items):
        output.append("• ", style="bold cyan")
        output.append(str(item))
        if index < len(items) - 1:
            output.append("\n")
    return output


def key_values(pairs: list[tuple[str, str]]) -> Table:
    table = Table(show_header=False, box=box.SIMPLE, expand=True, pad_edge=False)
    table.add_column("Kunci", style="bold", no_wrap=True, ratio=1)
    table.add_column("Nilai", ratio=3)
    for key, value in pairs:
        table.add_row(str(key), str(value))
    return table


def rich_table(
    headers: list[str] | tuple[str, ...],
    rows: list[list[object]] | list[tuple[object, ...]],
    title: str | None = None,
) -> Table:
    table = Table(
        title=title,
        box=box.SIMPLE_HEAD,
        expand=True,
        header_style="bold cyan",
        title_style="bold",
    )
    for header in headers:
        table.add_column(str(header), overflow="fold")
    for row in rows:
        table.add_row(*[str(cell) for cell in row])
    return table


def home_content() -> Group:
    project_count = len(all_projects())
    method_count = len(all_methods())
    dataset_count = len(all_datasets())
    intro = Text()
    intro.append("Prototype-AI\n", style="bold cyan")
    intro.append(
        "Katalog proyek dan pustaka pembelajaran Artificial Intelligence "
        "berbasis terminal.\n\n",
        style="",
    )
    intro.append("Gunakan sidebar untuk menjelajah. ", style="")
    intro.append("Tekan ", style="")
    intro.append("?", style="bold yellow")
    intro.append(" untuk bantuan keybinding.\n", style="")
    stats = rich_table(
        ["Bagian", "Jumlah", "Isi"],
        [
            ["Project Catalog", project_count, "Contoh proyek pendidikan dan produktivitas"],
            ["AI Method Library", method_count, "Materi metode yang dapat dibuka mandiri"],
            ["Dataset", dataset_count, "Dataset sintetis yang dapat ditelusuri"],
        ],
        title="Ringkasan",
    )
    guide = Group(
        Text("Alur yang disarankan", style="bold"),
        bullets(
            [
                "Buka Projects, pilih proyek, lalu baca Ringkasan, Metode, Hubungan, dan Dataset.",
                "Di tab Demo, isi form dan tekan Jalankan untuk melihat proses algoritma.",
                "Buka Methods untuk mempelajari satu metode tanpa memilih proyek lebih dulu.",
                "Buka Datasets untuk menelusuri file, kolom, contoh baris, dan pemakai dataset.",
            ]
        ),
    )
    return Group(intro, stats, Text(""), guide)


def project_summary(project: dict) -> Group:
    return Group(
        key_values(
            [
                ("Kategori", project["category"]),
                ("Ringkasan", project["summary"]),
                ("Dataset", f"datasets/{project['data']['dataset']}"),
            ]
        ),
        heading("Permasalahan"),
        body(project["problem"]),
        heading("Tujuan"),
        body(project["goal"]),
        heading("Skenario dan Gambaran Data"),
        body(project["scenario"]),
        heading("Input"),
        bullets(project["input"]),
        heading("Output"),
        bullets(project["output"]),
        heading("Keterbatasan Data"),
        body(project["data"]["limitations"]),
    )


def project_methods(project: dict) -> Group:
    entries = {method["id"]: method for method in all_methods()}
    renderables: list[object] = [
        Text(
            "Tiga metode dipilih untuk peran yang berbeda. Tidak semuanya harus menjadi satu pipeline.",
            style="italic",
        )
    ]
    for index, method in enumerate(project["methods"], start=1):
        entry = entries[method["id"]]
        renderables.append(heading(f"{index}. {entry['name']}"))
        renderables.append(Text("Mengapa dipilih", style="bold"))
        renderables.append(body(method["reason"]))
        renderables.append(Text("Peran dalam proyek", style="bold"))
        renderables.append(body(method["role"]))
    return Group(*renderables)


def project_relationships(project: dict) -> Group:
    renderables: list[object] = []
    for index, relationship in enumerate(project["relationships"], start=1):
        renderables.append(heading(f"{index}. {relationship['title']}"))
        renderables.append(body(relationship["description"]))
    renderables.append(
        Text(
            "Hubungan di atas menjelaskan pembagian tugas teknis. Tidak ada keharusan "
            "menjalankan semua metode secara berurutan.",
            style="italic",
        )
    )
    return Group(*renderables)


def _dataset_table(relative_path: str, limit: int | None = None) -> Table:
    rows = load_csv(relative_path)
    columns = list(rows[0].keys()) if rows else []
    selected = rows[:limit] if limit else rows
    return rich_table(
        columns,
        [[row[column] for column in columns] for row in selected],
        title=f"Contoh data: {relative_path}",
    )


def project_dataset(project: dict) -> Group:
    relative = project["data"]["dataset"]
    rows = load_csv(relative)
    info = key_values(
        [
            ("Path", f"datasets/{relative}"),
            ("Lokasi absolut", str(dataset_path(relative))),
            ("Jumlah baris", str(len(rows))),
            ("Deskripsi", project["data"]["description"]),
            ("Kolom", project["data"]["columns"]),
        ]
    )
    return Group(info, _dataset_table(relative, limit=10))


def method_content(method_id: str, section: str) -> Group:
    module = get_method_module(method_id)
    content = module.CONTENT
    if section == "definition":
        renderables: list[object] = [heading("Pengertian")]
        renderables.extend(body(paragraph) for paragraph in content["definition"])
        renderables.append(heading("Intuisi"))
        renderables.extend(body(paragraph) for paragraph in content["intuition"])
        return Group(*renderables)
    if section == "problems":
        return Group(
            heading("Permasalahan yang Dapat Diselesaikan"),
            bullets(content["problems"]),
            heading("Istilah Penting"),
            rich_table(["Istilah", "Penjelasan"], content["terms"]),
        )
    if section == "how":
        renderables = [heading("Cara Kerja Bertahap")]
        for title, explanation in content["steps"]:
            renderables.append(Text(title, style="bold"))
            renderables.append(body(explanation))
        example = content["example"]
        renderables.extend(
            [
                heading("Contoh Sederhana"),
                key_values(
                    [
                        ("Skenario", example["scenario"]),
                        ("Input", example["input"]),
                        ("Output", example["output"]),
                    ]
                ),
                Text("Penelusuran proses", style="bold"),
                bullets(example["walkthrough"]),
            ]
        )
        return Group(*renderables)
    if section == "tradeoffs":
        return Group(
            heading("Kelebihan"),
            bullets(content["pros"]),
            heading("Keterbatasan"),
            bullets(content["cons"]),
            heading("Cocok Digunakan Ketika"),
            bullets(content["when_fit"]),
            heading("Kurang Cocok Ketika"),
            bullets(content["when_not_fit"]),
        )
    if section == "internal":
        renderables = [
            heading("Proses Internal Algoritma"),
            body(
                "Bagian ini menjelaskan mekanisme di balik layar. Angka dan rumus "
                "ditampilkan agar dapat diverifikasi pada demonstrasi."
            ),
        ]
        renderables.extend(body(paragraph) for paragraph in content["internal"])
        return Group(*renderables)
    return Group(body("Bagian tidak dikenal."))


def method_demo_intro(method_id: str) -> Group:
    module = get_method_module(method_id)
    return Group(
        heading(module.NAME),
        body(module.SUMMARY),
        Text(
            "Pilih salah satu form demonstrasi di bawah. Hasil akan muncul inline "
            "di panel kanan.",
            style="italic",
        ),
    )


def dataset_detail(dataset: dict) -> Group:
    rows = load_csv(dataset["path"])
    info = key_values(
        [
            ("Path", f"datasets/{dataset['path']}"),
            ("Lokasi absolut", str(dataset_path(dataset["path"]))),
            ("Jumlah baris", str(len(rows))),
            ("Deskripsi", dataset["description"]),
        ]
    )
    return Group(
        info,
        heading("Kolom"),
        rich_table(["Kolom", "Keterangan"], dataset["columns"]),
        heading("Contoh Data"),
        _dataset_table(dataset["path"], limit=8),
        heading("Dipakai Oleh"),
        bullets(dataset["used_by"]),
    )


def about_content(problems: list[str]) -> Group:
    intro = Text()
    intro.append(f"Prototype-AI versi {__version__}\n", style="bold cyan")
    intro.append(
        "Platform pembelajaran berbasis terminal: katalog proyek, pustaka metode, "
        "dataset, dan demonstrasi interaktif. Aplikasi ini bukan sistem AI produksi."
    )
    tech = rich_table(
        ["Komponen", "Keterangan"],
        [
            ["Python", "Bahasa utama, 3.10+"],
            ["NumPy", "Operasi numerik dan implementasi algoritma"],
            ["Textual", "Antarmuka TUI dan widget interaktif"],
            ["Rich", "Render teks, tabel, dan panel"],
            ["Pytest", "Pengujian algoritma, form demo, dan TUI"],
            ["Dataset", "CSV/JSON sintetis di folder datasets/"],
        ],
    )
    integrity = Group(
        heading("Pemeriksaan Integritas"),
        Text("Tidak ada masalah." if not problems else f"Ditemukan {len(problems)} masalah:", style="bold"),
        bullets(problems) if problems else Text(""),
    )
    return Group(
        intro,
        heading("Teknologi"),
        tech,
        integrity,
        heading("Prinsip"),
        body(
            "Prioritas aplikasi adalah kualitas materi dan demonstrasi. Algoritma utama "
            "ditulis eksplisit agar proses internalnya dapat dipelajari, bukan disembunyikan "
            "di balik satu fungsi library."
        ),
    )
