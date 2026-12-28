"""Test degli scenari vari (senza JVM)."""

import yaml

from src.utils.scenarios import Scenario, make_scenario, varied_settings

with open("config/default_config.yaml", encoding="utf-8") as f:
    SETTINGS = yaml.safe_load(f)["decision"]["scenarios"]


def test_same_seed_gives_same_scenario():
    assert make_scenario(SETTINGS, 7) == make_scenario(SETTINGS, 7)


def test_scenarios_cover_everything_and_never_repeat_a_nation():
    scenarios = [make_scenario(SETTINGS, seed) for seed in range(3000)]
    assert {s.nation for s in scenarios} == set(SETTINGS["nations"])
    assert {s.map_type for s in scenarios} == set(SETTINGS["map_types"])
    assert {s.map_size for s in scenarios} == {n for n, size in SETTINGS["sizes"].items() if size["weight"] > 0}
    for s in scenarios:
        low, high = SETTINGS["sizes"][s.map_size]["opponents"]
        assert low <= len(s.opponents) <= high
        assert len({s.nation, *s.opponents}) == len(s.opponents) + 1


def test_names_with_spaces_fit_the_protocol():
    scenario = Scenario("The Huns", ("Rome", "The Ottomans"), "Inner Sea", "Small")
    assert scenario.arguments == ("Rome,The_Ottomans", "The_Huns Inner_Sea Small")


def test_full_games_add_only_the_city_states():
    full = {**SETTINGS, "minor_powers": True}
    for seed in range(50):
        plain, complete = make_scenario({**SETTINGS, "minor_powers": False}, seed), make_scenario(full, seed)
        assert plain.city_states is None
        assert complete.city_states == SETTINGS["sizes"][complete.map_size]["city_states"]
        assert complete.arguments == (plain.arguments[0], f"{plain.arguments[1]} {complete.city_states}")


def test_speeds_follow_the_weights_and_change_nothing_else():
    mixed = {**SETTINGS, "speeds": {"Quick": {"weight": 1, "max_turns": 500}, "Epic": {"weight": 1, "max_turns": 1000}}}
    without = {key: value for key, value in SETTINGS.items() if key != "speeds"}
    speeds = set()
    for seed in range(50):
        plain, timed = make_scenario(without, seed), make_scenario(mixed, seed)
        assert plain.speed is None and plain.max_turns is None
        assert timed.max_turns == mixed["speeds"][timed.speed]["max_turns"]
        assert (timed.nation, timed.opponents, timed.map_type, timed.map_size) == (plain.nation, plain.opponents, plain.map_type, plain.map_size)
        speeds.add(timed.speed)
    assert speeds == {"Quick", "Epic"}


def test_speed_travels_with_the_map_size():
    assert Scenario("Rome", ("Siam",), "Inner Sea", "Small", None, "Epic", max_turns=1000).arguments[1] == "Rome Inner_Sea Small/Epic"
    assert Scenario("Rome", ("Siam",), "Inner Sea", "Small", 6, "Epic", max_turns=1000).arguments[1] == "Rome Inner_Sea Small/Epic 6"
    assert Scenario("Rome", ("Siam",), "Inner Sea", "Small", 6, "Epic", "My Mod").arguments[1] == "Rome Inner_Sea Small/Epic/My_Mod 6"


def test_mod_games_include_its_nations_and_leave_the_others_alone():
    speeds = {"Quick": {"weight": 1, "max_turns": 500}}
    plain = {**SETTINGS, "speeds": speeds, "mod": None}
    mixed = {**plain, "mod": {"name": "Prova", "share": 0.5, "nations": [f"Civ {i}" for i in range(12)], "folder": "."}}
    with_mod = 0
    for seed in range(200):
        before, after = make_scenario(plain, seed), make_scenario(mixed, seed)
        names = {after.nation, *after.opponents}
        assert len(names) == len(after.opponents) + 1
        if after.mod:
            with_mod += 1
            assert after.arguments[1].split()[2].endswith("/Quick/Prova")
        else:
            assert after == before and not names & set(mixed["mod"]["nations"])
    assert 60 < with_mod < 140


def test_varied_settings_add_the_mod_of_the_config():
    mod = {"name": "Prova", "share": 1, "nations": ["Illyria"], "folder": "."}
    scenarios = {**SETTINGS, "speeds": {"Quick": {"weight": 1, "max_turns": 500}}}
    assert make_scenario(varied_settings({"scenarios": scenarios, "mod": mod}), 1).mod == "Prova"
    assert make_scenario(varied_settings({"scenarios": scenarios}), 1).mod is None
