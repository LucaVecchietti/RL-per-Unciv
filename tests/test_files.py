"""Test della scrittura di file letti da altri programmi."""

from pathlib import Path

import pytest

from src.utils.files import write_atomic


def test_retries_while_another_program_holds_the_file(tmp_path, monkeypatch):
    target, original, calls = tmp_path / "r.json", Path.replace, []

    def busy_twice(self, destination):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("in uso")
        return original(self, destination)

    monkeypatch.setattr(Path, "replace", busy_twice)
    write_atomic(target, "ciao", wait=0)
    assert target.read_text(encoding="utf-8") == "ciao" and len(calls) == 3


def test_gives_up_when_the_file_stays_locked(tmp_path, monkeypatch):
    def locked(self, destination):
        raise PermissionError("in uso")

    monkeypatch.setattr(Path, "replace", locked)
    with pytest.raises(PermissionError):
        write_atomic(tmp_path / "r.json", "ciao", attempts=2, wait=0)
