"""Akses katalog proyek untuk TUI dan pengujian."""

from __future__ import annotations

from ..projects import PROJECTS, get_project_module

REQUIRED_PROJECT_FIELDS = [
    "id",
    "number",
    "name",
    "category",
    "problem",
    "goal",
    "scenario",
    "data",
    "input",
    "output",
    "methods",
    "relationships",
]

CATEGORY_ORDER = ["Pendidikan", "Produktivitas"]


def all_projects() -> list[dict]:
    return list(PROJECTS)


def projects_by_category() -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {category: [] for category in CATEGORY_ORDER}
    for project in PROJECTS:
        grouped.setdefault(project["category"], []).append(project)
    return grouped


def get_project_by_number(number: int) -> dict:
    for project in PROJECTS:
        if project["number"] == number:
            return project
    raise KeyError(f"Nomor proyek tidak dikenal: {number}")


def project_demo(project_id: str):
    return get_project_module(project_id).run_demo


def project_method_details(project: dict) -> list[dict]:
    return project["methods"]


def validate_catalog() -> list[str]:
    """Validasi konsistensi metadata untuk pengujian dan pemeriksaan manual."""
    from ..data.loader import dataset_path
    from ..methods import method_ids

    problems: list[str] = []
    valid_methods = set(method_ids())
    seen_numbers = set()
    seen_ids = set()
    for project in PROJECTS:
        for field in REQUIRED_PROJECT_FIELDS:
            if field not in project or not project[field]:
                problems.append(f"{project.get('id', '?')}: field '{field}' kosong")
        project_id = project.get("id")
        if project_id in seen_ids:
            problems.append(f"ID proyek duplikat: {project_id}")
        seen_ids.add(project_id)
        number = project.get("number")
        if number in seen_numbers:
            problems.append(f"Nomor proyek duplikat: {number}")
        seen_numbers.add(number)
        methods = project.get("methods", [])
        if len(methods) != 3:
            problems.append(f"{project_id}: harus memiliki tepat 3 metode, ditemukan {len(methods)}")
        for method in methods:
            if method.get("id") not in valid_methods:
                problems.append(f"{project_id}: metode tidak dikenal {method.get('id')}")
            if not method.get("reason") or not method.get("role"):
                problems.append(f"{project_id}: alasan/peran metode {method.get('id')} kosong")
        if not project.get("relationships"):
            problems.append(f"{project_id}: hubungan antarmetode kosong")
        try:
            dataset_path(project["data"]["dataset"])
        except (KeyError, FileNotFoundError) as exc:
            problems.append(f"{project_id}: dataset bermasalah ({exc})")
    expected = set(range(1, 13))
    if seen_numbers != expected:
        problems.append(f"Nomor proyek tidak lengkap: {sorted(seen_numbers)}")
    return problems
