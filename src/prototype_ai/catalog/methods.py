"""Akses metadata dan materi AI Method Library."""

from __future__ import annotations

from ..methods import METHODS, get_method, get_method_module

METHOD_ORDER = [method["id"] for method in METHODS]


def all_methods() -> list[dict[str, str]]:
    return list(METHODS)


def get_method_entry(method_id: str) -> dict[str, str]:
    return get_method(method_id)


def get_content(method_id: str) -> dict:
    return get_method_module(method_id).CONTENT


def method_demo(method_id: str):
    return get_method_module(method_id).run_demo


def validate_methods() -> list[str]:
    problems: list[str] = []
    seen = set()
    for method in METHODS:
        method_id = method["id"]
        if method_id in seen:
            problems.append(f"ID metode duplikat: {method_id}")
        seen.add(method_id)
        module = get_method_module(method_id)
        content = module.CONTENT
        required = [
            "definition",
            "intuition",
            "problems",
            "terms",
            "steps",
            "example",
            "pros",
            "cons",
            "when_fit",
            "when_not_fit",
            "internal",
        ]
        for field in required:
            if not content.get(field):
                problems.append(f"{method_id}: bagian '{field}' kosong")
        example = content.get("example", {})
        for field in ["scenario", "input", "output", "walkthrough"]:
            if not example.get(field):
                problems.append(f"{method_id}: contoh bagian '{field}' kosong")
        if not hasattr(module, "run_demo"):
            problems.append(f"{method_id}: run_demo tidak tersedia")
    if len(METHODS) != 7:
        problems.append(f"Jumlah metode harus 7, ditemukan {len(METHODS)}")
    return problems
