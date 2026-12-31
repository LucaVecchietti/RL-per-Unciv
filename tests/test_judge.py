"""Test del giudice che valuta i confronti dalla situazione vera (senza JVM)."""

import numpy as np
import pytest
import torch

from src.agents.judge import Judge, judges, standing


def measure(score, rival=100, **others):
    return {"ended": False, "me": [score, 10, 5, 20, 50, 12, 300, 4, 8, 3], "opp": [rival, 10, 5, 20, 50, 12, 300, -2, 8, 3] if rival else None, "cities": 2, **others}


def make_points(games=60, seed=0):
    rng = np.random.default_rng(seed)
    won = rng.random(games) < 0.5
    return [(g, turn, measure(100 * np.exp((0.8 if won[g] else -0.8) + 0.3 * rng.normal()))) for g in range(games) for turn in (20.0, 60.0, 100.0)], won.tolist()


def test_judge_prefers_the_better_real_situation():
    points, won = make_points()
    judge = judges(points, won, 5, 0.01)[0]
    assert judge.chance(60, measure(250)) > 0.8 > 0.2 > judge.chance(60, measure(40))
    assert judge.gain(60, measure(100), measure(200)) > 0 and judge.gain(60, measure(100), measure(100)) == 0


def test_judge_ignores_what_the_playing_networks_believe():
    points, won = make_points()
    judge = judges(points, won, 5, 0.01)[0]
    assert judge.gain(60, measure(100, values={"civ": 0.1}), measure(100, values={"civ": 0.9})) == 0


def test_a_finished_game_counts_for_its_outcome():
    points, won = make_points()
    judge = judges(points, won, 5, 0.01)[0]
    lost, victory = {"ended": True, "won": False}, {"ended": True, "won": True}
    assert judge.gain(60, lost, victory) == 1 and judge.gain(60, victory, victory) == 0
    assert judge.gain(60, lost, measure(100)) == pytest.approx(judge.chance(60, measure(100)))


def test_nobody_judges_a_game_whose_outcome_it_has_seen():
    points, won = make_points()
    before = judges(points, won, 5, 0.01)
    changed = [not won[0], *won[1:]]
    after = judges(points, changed, 5, 0.01)
    assert before[0].chance(60, measure(150)) == after[0].chance(60, measure(150))
    assert any(a.chance(60, measure(150)) != b.chance(60, measure(150)) for a, b in zip(before, after))


def test_unknown_rival_and_unhappiness_are_accepted():
    assert np.isfinite(standing(10, measure(50, None))).all()
    assert standing(10, measure(50))[17] == pytest.approx(0.3)  # felicità 4 contro -2


def test_a_game_with_many_situations_does_not_count_more():
    points, won = make_points(20)
    situations, games = np.stack([standing(t, m) for _, t, m in points]), np.array([g for g, _, _ in points])
    outcomes = np.array(won, float)[games]
    crowded = np.concatenate([np.arange(len(games)), np.repeat(np.flatnonzero(games == 0), 9)])
    plain, heavy = Judge.fit(situations, outcomes, games, 0.1), Judge.fit(situations[crowded], outcomes[crowded], games[crowded], 0.1)
    assert heavy.chance(60, measure(100)) == pytest.approx(plain.chance(60, measure(100)), abs=0.1)


def test_judge_can_be_trained_where_gradients_are_off():
    points, won = make_points()
    with torch.no_grad():
        assert judges(points, won, 5, 0.01)[0].chance(60, measure(250)) > 0.8
