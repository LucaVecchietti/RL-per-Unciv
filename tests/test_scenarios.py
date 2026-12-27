"""Test degli scenari vari (senza JVM)."""

import yaml

from src.utils.scenarios import Scenario, make_scenario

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
