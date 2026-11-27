"""Pengujian entry point aplikasi."""

from __future__ import annotations

import pytest

from prototype_ai.main import main


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "prototype-ai" in capsys.readouterr().out


def test_main_starts_tui(monkeypatch):
    calls = []

    class FakeApp:
        def run(self):
            calls.append(True)

    monkeypatch.setattr("prototype_ai.main.PrototypeAIApp", FakeApp)
    assert main([]) == 0
    assert calls == [True]
