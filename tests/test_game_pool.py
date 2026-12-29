"""Test delle partite in parallelo quando la memoria è poca."""

import os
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


def fake_player(config: dict, payload: dict):
    """Compito di prova: riporta processo e payload, fallisce su un seed, può far morire il processo."""
    def task(game: object, seed: int) -> dict:
        if seed == payload.get("broken"):
            raise game_pool.EngineError("rotta")
        if seed == payload.get("deadly"):
            os._exit(3)
        time.sleep(0.2)
        return {"seed": seed, "process": os.getpid(), "gift": payload["gift"]}
    return task


def test_each_game_has_its_own_process() -> None:
    config = {"decision": {"jar_path": "assente.jar", "timeout": 1}}  # la JVM parte solo alla prima domanda, che qui non c'è
    results = dict(game_pool.run_games_apart(config, range(8), fake_player, {"gift": [1, 2], "broken": 5}, 3))
    assert set(results) == set(range(8)) - {5}  # quella rotta si salta
    processes = {r["process"] for r in results.values()}
    assert 1 < len(processes) <= 3 and os.getpid() not in processes
    assert all(r["seed"] == seed and r["gift"] == [1, 2] for seed, r in results.items())


def test_a_dead_process_is_reported_instead_of_waiting_forever() -> None:
    config = {"decision": {"jar_path": "assente.jar", "timeout": 1}}
    with pytest.raises(RuntimeError, match="codice 3"):
        list(game_pool.run_games_apart(config, range(4), fake_player, {"gift": 0, "deadly": 1}, 2))
