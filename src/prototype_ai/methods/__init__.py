"""Registry tujuh materi AI Method Library."""

from __future__ import annotations

from types import ModuleType

from . import (
    clustering,
    decision_tree,
    fuzzy_logic,
    neural_network,
    nlp,
    q_learning,
    supervised_learning,
)

METHOD_MODULES: list[ModuleType] = [
    supervised_learning,
    decision_tree,
    neural_network,
    clustering,
    q_learning,
    fuzzy_logic,
    nlp,
]

METHODS = [
    {
        "id": module.METHOD_ID,
        "name": module.NAME,
        "summary": module.SUMMARY,
    }
    for module in METHOD_MODULES
]

_BY_ID = {module.METHOD_ID: module for module in METHOD_MODULES}


def get_method_module(method_id: str) -> ModuleType:
    try:
        return _BY_ID[method_id]
    except KeyError as exc:
        raise KeyError(f"Metode tidak dikenal: {method_id}") from exc


def get_method(method_id: str) -> dict[str, str]:
    for method in METHODS:
        if method["id"] == method_id:
            return method
    raise KeyError(f"Metode tidak dikenal: {method_id}")


def method_ids() -> list[str]:
    return [method["id"] for method in METHODS]
