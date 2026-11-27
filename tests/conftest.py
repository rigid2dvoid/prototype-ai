"""Fixture pengujian TUI dan form demo."""

from __future__ import annotations

import pytest


@pytest.fixture
def form_defaults():
    def factory(form):
        return {field.name: field.default for field in form.fields}

    return factory
