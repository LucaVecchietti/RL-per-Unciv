"""Test della raccolta di confronti (senza JVM)."""

import numpy as np
import pytest

from record_trials import Step, Watcher, alternative, kept, pick, reach

DOMAINS = {"tech": "civ", "unit": "unit"}


def step(kind="tech", options=("Pottery", "Mining", "Archery"), action=0, chances=(0.8, 0.2, 0.0), known=True):
    return Step(5, kind, options, action, {"encoded": (), "chances": list(chances)} if known else {})


def seen(turn, value, kind="tech"):
    return {"type": kind, "turn": turn, "value": value, "me": [turn], "opp": [1], "cities": 2}


def test_step_recognises_only_the_same_question():
    question = {"type": "tech", "options": [["Pottery", 1], ["Mining", 1], ["Archery", 2]]}
    assert step().matches(question)
    assert not step().matches({**question, "options": question["options"][:2]})
    assert not step(kind="unit").matches(question)


def test_pick_alternates_domains_and_skips_forced_or_unknown_choices():
    steps = [step("unit") for _ in range(50)] + [step(), step(options=("Pottery",)), step(known=False)]
    chosen = pick(steps, DOMAINS, 4, np.random.default_rng(0))
    assert len(set(chosen)) == 4 and 50 in chosen and not {51, 52} & set(chosen)
    assert pick([step(options=("Pottery",))], DOMAINS, 4, np.random.default_rng(0)) == []


def test_alternative_is_never_the_choice_already_made():
    rng = np.random.default_rng(0)
    assert {alternative(step(), 1.0, rng) for _ in range(30)} == {1}  # la terza ha probabilità nulla
    assert {alternative(step(), 0.0, rng) for _ in range(60)} == {1, 2}
    assert alternative(step(chances=(1.0, 0.0, 0.0)), 1.0, rng) in (1, 2)


def test_watcher_averages_the_last_turns_of_each_horizon():
    watcher = Watcher(DOMAINS)
    for turn, value in ((101, 0.9), (109, 0.2), (110, 0.4), (111, 0.9)):
        watcher.see(seen(turn, value))
    watcher.see(seen(110, 0.6, "unit"))
    found = watcher.measure(100, [10], 2, {"winner": "", "me": [5], "won": False})
    assert found[10]["values"] == {"civ": pytest.approx(0.3), "unit": pytest.approx(0.6)}
    assert found[10]["me"] == [110] and not found[10]["ended"]


def test_watcher_uses_the_outcome_of_games_already_over():
    watcher = Watcher(DOMAINS)
    for turn in (109, 110, 115):
        watcher.see(seen(turn, 0.5))
    found = watcher.measure(100, [10, 30], 4, {"winner": "Rome", "me": [5], "won": False})
    assert not found[10]["ended"] and found[30] == {"ended": True, "won": False, "winner": "Rome", "victory": "", "turn": 115}
    assert watcher.measure(100, [10, 30], 4, {"winner": "", "me": [5], "won": False}) is None
    assert watcher.measure(100, [30], 4, {"winner": "", "me": [0], "won": False})[30]["ended"]


def test_only_a_share_of_the_starts_reaches_the_farthest_step():
    rng = np.random.default_rng(0)
    long = [reach([80, 5, 40], 0.25, rng) for _ in range(400)]
    assert all(steps in ([5, 40], [5, 40, 80]) for steps in long)
    assert 60 < sum(80 in steps for steps in long) < 140
    assert reach([30], 0.0, rng) == [30]


def test_work_already_done_is_not_repeated(tmp_path):
    calls = []

    def make():
        calls.append(1)
        return {"confronti": 3}

    assert kept(tmp_path / "30.pkl", make) == kept(tmp_path / "30.pkl", make) == {"confronti": 3}
    assert len(calls) == 1 and [p.name for p in tmp_path.iterdir()] == ["30.pkl"]


def test_interrupted_work_leaves_nothing_behind(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        kept(tmp_path / "30.pkl", lambda: (_ for _ in ()).throw(KeyboardInterrupt))
    assert not list(tmp_path.iterdir())
