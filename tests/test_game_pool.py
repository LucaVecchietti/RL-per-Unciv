"""Test delle partite in parallelo quando la memoria è poca."""

import threading
import time

import pytest

from src.utils import game_pool
from src.utils.memory import free_memory_mb


class FakeGame:
    """Partita finta che conta le chiusure."""

    closed = 0

    @classmethod
    def from_config(cls, config: dict) -> "FakeGame":
        return cls()

    def close(self) -> None:
        FakeGame.closed += 1


def most_together(monkeypatch: pytest.MonkeyPatch, free: int) -> int:
    """Gioca 6 partite finte con 3 lavoratori e restituisce quante se ne sono viste insieme al massimo."""
    monkeypatch.setattr(game_pool, "DecisionGame", FakeGame)
    monkeypatch.setattr(game_pool, "free_memory_mb", lambda: free)
    lock, now, most = threading.Lock(), 0, 0

    def task(game: FakeGame, seed: int) -> dict:
        nonlocal now, most
        with lock:
            now += 1
            most = max(most, now)
        time.sleep(0.05)
        with lock:
            now -= 1
        return {"seed": seed}

    config = {"decision": {"memory": {"min_free_mb": 1000, "wait": 0.01}}}
    assert dict(game_pool.run_games(config, range(6), task, 3)) == {seed: {"seed": seed} for seed in range(6)}
    return most


def test_low_memory_plays_one_game_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeGame.closed = 0
    assert most_together(monkeypatch, 500) == 1
    assert FakeGame.closed > 3  # chi aspetta libera la memoria della propria JVM, oltre alla chiusura finale


def test_enough_memory_plays_together(monkeypatch: pytest.MonkeyPatch) -> None:
    assert most_together(monkeypatch, 2000) > 1


def test_free_memory_is_plausible() -> None:
    free = free_memory_mb()
    assert free is None or 0 < free < 10_000_000
