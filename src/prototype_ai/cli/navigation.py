"""Navigasi utama aplikasi.

Semua alur menu berada di sini. Setiap bagian selalu dapat kembali ke menu
sebelumnya; input tidak valid ditangani oleh ``Display`` tanpa menghentikan
aplikasi.
"""

from __future__ import annotations

from collections.abc import Callable

from ..catalog.methods import (
    METHOD_ORDER,
    all_methods,
    method_demo,
    validate_methods,
)
from ..catalog.projects import (
    all_projects,
    get_project_by_number,
    project_demo,
    validate_catalog,
)
from ..data.loader import check_datasets
from ..data.registry import all_datasets
from . import menu
from .display import Display


class App:
    def __init__(self, ui: Display) -> None:
        self.ui = ui

    # ------------------------------------------------------------------ helpers
    def _run_demo(self, demo: Callable, label: str) -> None:
        self.ui.section(f"Demonstrasi: {label}")
        try:
            demo(self.ui)
        except (KeyboardInterrupt, EOFError):
            raise
        except Exception as exc:  # tampilkan kesalahan agar sesi tidak berhenti
            self.ui.error(f"Demonstrasi gagal: {exc}")
            self.ui.info(
                "Periksa input dan dataset. Jika masalah berlanjut, jalankan pengujian "
                "atau buka issue dengan menyertakan pesan di atas."
            )
        self.ui.pause()

    # -------------------------------------------------------------------- utama
    def run(self) -> None:
        while True:
            choice = menu.main_menu(self.ui)
            if choice == 0:
                self.ui.blank()
                self.ui.success("Terima kasih telah menggunakan Prototype-AI. Sampai jumpa!")
                return
            if choice == 1:
                self.project_catalog()
            elif choice == 2:
                self.method_library()
            elif choice == 3:
                self.dataset_explorer()
            elif choice == 4:
                self.show_about()

    # ----------------------------------------------------------------- katalog
    def project_catalog(self) -> None:
        while True:
            choice = menu.project_catalog_menu(self.ui)
            if choice == 0:
                return
            try:
                project = get_project_by_number(choice)
            except KeyError:
                self.ui.warning("Proyek tidak ditemukan.")
                continue
            self.project_detail(project)

    def project_detail(self, project: dict) -> None:
        menu.project_detail(self.ui, project)
        while True:
            choice = menu.project_menu(self.ui)
            if choice == 0:
                return
            if choice in (1, 2, 3):
                try:
                    self.project_method_detail(project, choice - 1)
                except IndexError:
                    self.ui.warning("Metode tidak tersedia.")
            elif choice == 4:
                menu.project_relationships(self.ui, project)
                self.ui.pause()
            elif choice == 5:
                self._run_demo(project_demo(project["id"]), project["name"])
            elif choice == 6:
                try:
                    menu.project_dataset(self.ui, project)
                except Exception as exc:
                    self.ui.error(f"Gagal membaca dataset: {exc}")
                self.ui.pause()

    def project_method_detail(self, project: dict, index: int) -> None:
        menu.project_method_detail(self.ui, project, index)
        method_id = project["methods"][index]["id"]
        while True:
            choice = self.ui.menu(
                [
                    (1, "Buka materi umum metode ini"),
                    (2, "Lihat hubungan antar metode"),
                    (0, "Kembali ke detail proyek"),
                ],
                "Pilih menu",
            )
            if choice == 0:
                return
            if choice == 1:
                self.method_detail(method_id)
            elif choice == 2:
                menu.project_relationships(self.ui, project)
                self.ui.pause()

    # ------------------------------------------------------------ method library
    def method_library(self) -> None:
        while True:
            choice = menu.method_library_menu(self.ui)
            if choice == 0:
                return
            if 1 <= choice <= len(METHOD_ORDER):
                self.method_detail(METHOD_ORDER[choice - 1])

    def method_detail(self, method_id: str) -> None:
        menu.method_home(self.ui, method_id)
        while True:
            choice = menu.method_menu(self.ui)
            if choice == 0:
                return
            if choice == 1:
                menu.method_definition(self.ui, method_id)
            elif choice == 2:
                menu.method_problems_terms(self.ui, method_id)
            elif choice == 3:
                menu.method_how_example(self.ui, method_id)
            elif choice == 4:
                menu.method_tradeoffs(self.ui, method_id)
            elif choice == 5:
                menu.method_internal(self.ui, method_id)
            elif choice == 6:
                entry = next(item for item in all_methods() if item["id"] == method_id)
                self._run_demo(method_demo(method_id), entry["name"])
                continue
            if choice in (1, 2, 3, 4, 5):
                self.ui.pause()

    # ----------------------------------------------------------------- dataset
    def dataset_explorer(self) -> None:
        mapping = menu.dataset_number_map()
        while True:
            choice = menu.dataset_explorer_menu(self.ui)
            if choice == 0:
                return
            dataset = mapping.get(choice)
            if dataset is None:
                self.ui.warning("Dataset tidak ditemukan.")
                continue
            try:
                menu.dataset_detail(self.ui, dataset)
            except Exception as exc:
                self.ui.error(f"Gagal membaca dataset: {exc}")
            self.ui.pause()

    # ------------------------------------------------------------------- about
    def show_about(self) -> None:
        problems = []
        problems.extend(validate_catalog())
        problems.extend(validate_methods())
        problems.extend(check_datasets())
        checks = {
            "projects": len(all_projects()),
            "methods": len(all_methods()),
            "datasets": len(all_datasets()),
            "problems": problems,
        }
        from .. import __version__

        menu.about(self.ui, __version__, checks)
        self.ui.pause()
