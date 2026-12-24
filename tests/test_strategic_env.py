"""Test dell'ambiente strategico con motore simulato."""
import json

import numpy as np
import pytest
import yaml

from src.envs.strategic_env import StrategicEnv, read_civ, read_map, share


def _civ(name, hist, cities=1, created=1, **extra):
    return {"civName": name, "statsHistory": hist, "cities": [{}] * cities, "citiesCreated": created, **extra}


def _save(env, turn, mine="S10N5W3H-4G-20", theirs="S30N5W3H2G5", **kw):
    raw = {"turns": turn, "civilizations": [
        _civ("India", {"9": "S1", str(turn or 10): mine}, cities=kw.get("my_cities", 1), diplomacy=kw.get("dip", {})),
        _civ("Rome", {str(turn): theirs}, cities=kw.get("opp_cities", 1))]}
    if kw.get("victory"):
        raw["victoryData"] = {"winningCiv": kw["victory"], "victoryType": "Scientific", "victoryTurn": turn}
    env.save_path.write_text(json.dumps(raw))


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = yaml.safe_load(open("config/default_config.yaml", encoding="utf-8"))
    jar = tmp_path / "u.jar"
    jar.write_bytes(b"x")
    (tmp_path / "saves").mkdir()
    cfg["paths"]["unciv_saves"] = str(tmp_path / "saves")
    cfg["strategic"].update(jar_path=str(jar), live_dir=str(tmp_path / "live"), max_turns=30, decision_turns=10)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    e = StrategicEnv(str(path))
    e.calls = []
    monkeypatch.setattr(e.headless, "new_duel", lambda *a: _save(e, 0, "", ""))
    e.next = {}
    monkeypatch.setattr(e.headless, "auto_turns",
                        lambda p, n, s: (e.calls.append((n, s)), _save(e, e._turn + n, **e.next)))
    return e


def test_read_civ_uses_latest_turn_and_negatives():
    raw = {"civilizations": [_civ("India", {"9": "S99", "10": "S5G-20H-3"})]}
    got = read_civ(raw, "India")
    assert (got["score"], got["gold"], got["happiness"]) == (5, -20, -3)


def test_share_handles_zero_and_negative():
    assert share(0, 0) == 0.5
    assert share(-5, 10) == 0.0


def test_reset_and_step_shapes(env):
    obs, info = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    low, high = env.cfg["train_seeds"]
    assert low <= info["map_seed"] <= high
    obs, reward, done, truncated, _ = env.step(1)
    assert env.observation_space.contains(obs)
    assert not done and not truncated
    assert env.calls[0] == (10, env.cfg["strategies"][env.strategy_names[1]])
    # quota 0.5 → 0.25
    assert reward == pytest.approx(env.cfg["reward"]["score_share"] * -0.25)


@pytest.mark.parametrize("state,outcome", [
    ({"opp_cities": 0}, "win"), ({"my_cities": 0}, "loss"),
    ({"victory": "India"}, "win"), ({"victory": "Rome"}, "loss"),
])
def test_decisive_outcomes(env, state, outcome):
    env.reset(seed=1)
    env.next = state
    _, _, done, _, info = env.step(0)
    assert done and info["outcome"] == outcome


def test_turn_limit_is_not_a_win(env):
    env.reset(seed=1)
    env.next = {"mine": "S90", "theirs": "S10"}
    for _ in range(3):
        _, _, done, _, info = env.step(0)
    assert done and info["outcome"] == "ahead"


def test_war_status_default(env):
    env.reset(seed=1)
    env.next = {"dip": {"Rome": {}}}
    env.step(0)
    assert env._war
    env.next = {"dip": {"Rome": {"diplomaticStatus": "Peace"}}}
    env.step(0)
    assert not env._war


def test_live_files_written(env):
    env.reset(options={"map_seed": 7})
    env.next = {"opp_cities": 0}
    env.step(0)
    live = json.loads((env.live_dir / "game_train_0.json").read_text())
    assert live["map_seed"] == 7 and live["outcome"] == "win" and len(live["history"]) == 1
    row = json.loads((env.live_dir / "results_train_0.jsonl").read_text())
    assert row["outcome"] == "win"


def test_failed_map_is_replaced_only_in_training(env, monkeypatch):
    seeds = []

    def flaky(_path, _diff, seed, _opp):
        seeds.append(seed)
        if len(seeds) == 1:
            raise RuntimeError("mappa non generabile")
        _save(env, 0, "", "")
    monkeypatch.setattr(env.headless, "new_duel", flaky)
    env.reset(seed=3)
    assert len(seeds) == 2
    seeds.clear()
    with pytest.raises(RuntimeError):
        env.reset(options={"map_seed": 5})


def test_read_map_owner_city_and_default_coordinates():
    """Il motore omette le coordinate nulle; confini, città e unità finiscono sulla casella giusta."""
    raw = {
        "tileMap": {"tileList": [
            {"baseTerrain": "Plains", "terrainFeatures": ["Hill"],
             "militaryUnit": {"owner": "India", "name": "Warrior"}},
            {"position": {"y": -2}, "baseTerrain": "Ocean", "civilianUnit": {"owner": "Rome", "name": "Worker"}},
        ]},
        "civilizations": [
            {"civName": "India", "cities": [{"name": "Delhi", "tiles": [{}], "population": {"population": 4},
                                             "isOriginalCapital": True}]},
            {"civName": "Rome"}]}
    got = read_map(raw, "Rome")
    assert got["tiles"] == [[0, 0, "Hill", 1, "Warrior", 1, "", 0], [0, -2, "Ocean", 0, "", 0, "Worker", 2]]
    assert got["cities"] == [[0, 0, "Delhi", 4, 1, True]]


def test_watch_mode_plays_one_turn_at_a_time(env, monkeypatch):
    """In modalità guarda ogni turno viene giocato e pubblicato separatamente."""
    monkeypatch.setattr("src.envs.strategic_env.time.sleep", lambda _s: None)
    env.watch_delay = 0.1
    env.reset(options={"map_seed": 1})
    env.step(0)
    assert [n for n, _ in env.calls] == [1] * 10
    assert env._turn == 10 and len(env._history) == 1
