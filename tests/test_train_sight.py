"""Lezioni di lettura della mappa."""

import copy
import pickle
import zlib

import numpy as np
import pytest
import torch
import yaml

import train_sight
from src.agents.decision_policy import DecisionPolicy, UnitEncoder
from src.agents.sight import detach_views
from tests.test_decisions import make_unit_decision
from tests.test_sight import make_view, sighted
from train_decision_rl import compact, pack, unpack
from train_sight import gather, record, teach

HYPER = {"epochs": 12, "patience": 12, "batch_size": 16, "learning_rate": 0.01, "value_weight": 0.1, "validation_fraction": 0.25}


def make_games(policy: DecisionPolicy, decision: dict, readable: bool) -> list[tuple]:
    """Partite in cui la scelta del maestro si legge dalla mappa (cibo scarso o abbondante), oppure cambia proprio in quelle tenute da parte."""
    rng = np.random.default_rng(0)
    games = []
    for number in range(24):
        rows, seen = [], []
        for turn in range(4):
            rich = bool(rng.integers(2))
            view = make_view(seed=100 * number + turn)
            grid = view.grid().copy()
            grid[1] = rng.integers(4, 6, grid[1].shape) if rich else rng.integers(0, 2, grid[1].shape)
            view = type(view)(view.width, view.height, zlib.compress(grid.tobytes()), view.rivals)
            choice = int(rich) if readable else 0 if number % 4 == 0 else 2
            rows.append(compact({**decision, "view": view, "action": 0, "teacher": choice}, policy))
        rows.append({**rows[-1], "teacher": -1})
        games.append(({"unit": pack(detach_views(rows, seen))}, {"won": number % 3 == 0}, seen))
    return games


def test_gather_keeps_each_decision_with_its_view_and_game() -> None:
    _, policy, decision = sighted(UnitEncoder, make_unit_decision())
    games = make_games(policy, decision, True)
    lessons, views = gather(iter(games), ["unit"], 3)
    assert len(views) == 96 and len(lessons["unit"].rows) == 72  # al massimo 3 per partita
    assert torch.bincount(lessons["unit"].game).tolist() == [3] * 24
    assert lessons["unit"].outcome.tolist() == [float(g % 3 == 0) for g in lessons["unit"].game.tolist()]
    for row, game in zip(lessons["unit"].rows, lessons["unit"].game.tolist()):
        assert unpack(row)[-1].view // 4 == game


def test_the_view_learns_what_the_teacher_reads_on_the_map() -> None:
    blind, policy, decision = sighted(UnitEncoder, make_unit_decision())
    lessons, views = gather(iter(make_games(policy, decision, True)), ["unit"], 10)
    before = copy.deepcopy(policy.state_dict())
    torch.manual_seed(0)
    history = teach(policy, blind, lessons["unit"], views, HYPER)
    best = min(history[1:], key=lambda m: m["total"])
    assert best["imitation"] < 0.7 * history[0]["imitation"] and best["agree"] > 0.9
    after = policy.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before if not k.startswith("sight."))
    assert any(not torch.equal(before[k], after[k]) for k in before if k.startswith("sight."))


def test_what_does_not_hold_in_other_games_is_discarded() -> None:
    blind, policy, decision = sighted(UnitEncoder, make_unit_decision())
    lessons, views = gather(iter(make_games(policy, decision, False)), ["unit"], 10)
    before = copy.deepcopy(policy.state_dict())
    history = teach(policy, blind, lessons["unit"], views, {**HYPER, "epochs": 2})
    assert all(m["total"] > history[1]["total"] for m in history[2:])
    assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items())


def test_too_few_games_are_refused() -> None:
    blind, policy, decision = sighted(UnitEncoder, make_unit_decision())
    lessons, views = gather(iter(make_games(policy, decision, True)[:1]), ["unit"], 10)
    with pytest.raises(ValueError, match="servono più partite"):
        teach(policy, blind, lessons["unit"], views, HYPER)


def test_recording_asks_what_the_teacher_would_do_with_each_unit(monkeypatch, tmp_path) -> None:
    """Senza "teach" il motore non dice la scelta del maestro per le unità, e la vista non avrebbe nulla da imparare."""
    _, policy, decision = sighted(UnitEncoder, make_unit_decision())
    config = yaml.safe_load(open("config/default_config.yaml", encoding="utf-8"))
    asked = []

    class Game:
        slot = 0

        def play(self, difficulty, seed, opponent, limit, types, choose, live, turns, scenario, keep):
            asked.append(types)
            played = {**decision, "teacher": 1}
            played["action"] = choose(played)
            keep(played)
            return [], {"won": True, "turn": 10, "me": [5], "opp": [3]}

    monkeypatch.setattr(train_sight, "run_games_apart", lambda config, seeds, setup, payload, workers:
                        ((seed, setup(config, payload)(Game(), seed)) for seed in seeds))
    paths = record(config, {"unit": policy}, 2, tmp_path)
    assert len(paths) == 2 and all({"unit", "teach", "view"} <= set(types) for types in asked)
    lessons, _ = gather((pickle.loads(path.read_bytes()) for path in paths), ["unit"], 10)
    assert lessons["unit"].teacher.tolist() == [1, 1]
    assert record(config, {"unit": policy}, 2, tmp_path) == paths and len(asked) == 2  # non si rigiocano
