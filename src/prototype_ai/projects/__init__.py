"""Kumpulan dua belas contoh proyek prototype-ai."""

from __future__ import annotations

from .education import (
    academic_classifier,
    adaptive_learning,
    feedback_analyzer,
    quiz_recommendation,
    student_performance,
    vocabulary_assistant,
)
from .productivity import (
    expense_planner,
    habit_analyzer,
    note_organizer,
    productivity_analyzer,
    schedule_assistant,
    task_prioritization,
)

PROJECT_MODULES = [
    student_performance,
    adaptive_learning,
    feedback_analyzer,
    quiz_recommendation,
    academic_classifier,
    vocabulary_assistant,
    task_prioritization,
    productivity_analyzer,
    schedule_assistant,
    note_organizer,
    habit_analyzer,
    expense_planner,
]

PROJECTS = [module.PROJECT for module in PROJECT_MODULES]
_BY_ID = {project["id"]: module for project, module in zip(PROJECTS, PROJECT_MODULES)}


def get_project_module(project_id: str):
    try:
        return _BY_ID[project_id]
    except KeyError as exc:
        raise KeyError(f"Proyek tidak dikenal: {project_id}") from exc


def get_project(project_id: str) -> dict:
    for project in PROJECTS:
        if project["id"] == project_id:
            return project
    raise KeyError(f"Proyek tidak dikenal: {project_id}")
