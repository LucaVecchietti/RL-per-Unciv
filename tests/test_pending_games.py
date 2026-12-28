"""Test del salvataggio delle partite del ciclo di RL in corso."""

from pathlib import Path

import torch

from src.utils.pending_games import PendingGames, fingerprint


def test_interrupted_cycle_is_resumed_only_by_the_same_nets(tmp_path: Path) -> None:
    folder = tmp_path / "ciclo"
    assert PendingGames(folder).begin("reti", [1, 2, 3]) == ([1, 2, 3], {})
    PendingGames(folder).add(2, ({"civ": b"dati"}, {"won": True}))
    assert PendingGames(folder).begin("reti", [7, 8]) == ([1, 2, 3], {2: ({"civ": b"dati"}, {"won": True})})
    assert PendingGames(folder).begin("altre", [7, 8]) == ([7, 8], {})
    assert PendingGames(folder).begin("altre", [9]) == ([7, 8], {})


def test_clear_starts_a_new_cycle(tmp_path: Path) -> None:
    pending = PendingGames(tmp_path)
    pending.begin("reti", [1])
    pending.add(1, ({}, {}))
    pending.clear()
    assert pending.begin("reti", [5]) == ([5], {})


def test_fingerprint_follows_the_weights() -> None:
    net = torch.nn.Linear(2, 2)
    before = fingerprint([net])
    assert fingerprint([net]) == before
    with torch.no_grad():
        net.weight[0, 0] += 1e-3
    assert fingerprint([net]) != before
