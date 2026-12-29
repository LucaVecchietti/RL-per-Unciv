"""Test dell'aggiornamento PPO sulle decisioni (senza JVM)."""

import copy

import numpy as np
import pytest
import torch

from src.agents.decision_policy import CivEncoder, DecisionPolicy, collate
from tests.test_decisions import VOCABULARY, make_decision
from train_decision_rl import GameSample, advantages, build_batch, compact, outcome, pack, predict, sample_game, unpack, update

HYPER = {"epochs": 4, "batch_size": 64, "clip": 0.2, "value_weight": 0.5, "reference_weight": 0.0, "max_grad_norm": 0.5}


def test_advantages_with_lambda_one_equal_outcome_minus_value():
    values = np.array([0.2, 0.5, 0.9])
    assert advantages(values, 1.0, 1.0) == pytest.approx([0.8, 0.5, 0.1])


def test_advantages_with_lambda_zero_are_one_step_changes():
    assert advantages(np.array([0.2, 0.5]), 0.0, 0.0) == pytest.approx([0.3, -0.5])


def test_update_prefers_the_winning_option():
    torch.manual_seed(0)
    policy = DecisionPolicy(CivEncoder(VOCABULARY), hidden=16, embedding=4).eval()
    reference = copy.deepcopy(policy)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.003)
    for _ in range(15):
        games = [([{**make_decision(), "action": action}], {"won": action == 1}) for action in [0, 1] * 16]
        update(policy, optimizer, build_batch(policy, reference, games, 0.95), HYPER)
    assert policy.choose(make_decision()) == 1
    logits, _ = policy(*collate(
        [policy.encoder.encode(make_decision())]))
    assert logits[0].softmax(0)[1] > 0.8


def test_predict_in_blocks_matches_single_pass():
    policy = DecisionPolicy(CivEncoder(VOCABULARY), hidden=16, embedding=4).eval()
    inputs = collate([policy.encoder.encode(make_decision(opponent=[i] * 10)) for i in range(5)])
    for blocks, whole in zip(predict(policy, inputs, size=2), policy(*inputs)):
        assert torch.allclose(blocks, whole, atol=1e-5)


def test_compact_decisions_and_block_size_do_not_change_the_batch():
    torch.manual_seed(0)
    policy = DecisionPolicy(CivEncoder(VOCABULARY), hidden=16, embedding=4).eval()
    wide = {**make_decision(options=(("Pottery", 1), ("Mining", 2), ("Agriculture", 3))), "action": 2}
    games = [([{**make_decision(), "action": 1}, wide], {"won": True}), ([{**make_decision(), "action": 0}], {"won": False})]
    whole = build_batch(policy, policy, games, 0.95)
    small = build_batch(policy, policy, [([compact(d, policy) for d in ds], r) for ds, r in games], 0.95, size=1)
    for key in ("action", "old", "gain", "target"):
        assert torch.allclose(whole[key], small[key], atol=1e-2)
    assert torch.allclose(whole["reference"][1], small["reference"][1], atol=1e-2)


def test_sampled_game_keeps_advantages_of_the_whole_game():
    torch.manual_seed(0)
    policy = DecisionPolicy(CivEncoder(VOCABULARY), hidden=16, embedding=4).eval()
    decisions = [{**make_decision(opponent=[i] * 10), "action": i % 2} for i in range(20)]
    values = torch.sigmoid(predict(policy, collate([policy.encoder.encode(d) for d in decisions]))[1]).numpy()
    gains = advantages(values.astype(np.float64), 1.0, 0.95)
    kept = sample_game(decisions, policy, True, 0.95, 5, np.random.default_rng(0))
    assert len(kept) == 5
    for row in kept:
        position = next(i for i, d in enumerate(decisions)
                        if np.array_equal(compact(d, policy)["encoded"][0], row["encoded"][0]))
        assert row["gain"] == pytest.approx(gains[position], abs=1e-3) and row["action"] == position % 2
    batch = build_batch(policy, policy, [(kept, {"won": True})], 0.95)
    assert len(batch["rows"]) == 5 and batch["target"].tolist() == pytest.approx([r["target"] for r in kept])
    assert "gain" not in sample_game(decisions, policy, True, 0.95, 20, np.random.default_rng(0))[0]


def test_sample_collected_while_playing_equals_the_whole_game() -> None:
    """Stessi vantaggi e obiettivi che si avrebbero tenendo tutte le decisioni, con in memoria solo quelle estratte."""
    torch.manual_seed(0)
    policy = DecisionPolicy(CivEncoder(VOCABULARY), hidden=16, embedding=4).eval()
    decisions = [make_decision(opponent=[i] * 10) for i in range(30)]
    values = torch.sigmoid(predict(policy, collate([policy.encode(d) for d in decisions]))[1]).numpy().astype(np.float64)
    gains = advantages(values, 1.0, 0.95)
    drawn = []
    for seed in range(200):
        sample = GameSample(5, np.random.default_rng(seed))
        for i, decision in enumerate(decisions):
            played = dict(decision)
            played["action"] = policy.choose(played, remember=i % 2 == 0)  # senza "remember" la stima si calcola a parte
            sample.add(played, policy)
            assert len(sample._rows) <= 5
        rows = sample.finish(1.0, 0.95)
        assert len(rows) == 5
        for row in rows:
            position = next(i for i, d in enumerate(decisions) if np.array_equal(compact({**d, "action": 0}, policy)["encoded"][0], row["encoded"][0]))
            drawn.append(position)
            assert row["gain"] == pytest.approx(gains[position], abs=1e-4)
            assert row["target"] == pytest.approx(min(1.0, values[position] + gains[position]), abs=1e-4)
    counts = np.bincount(drawn, minlength=30)  # attese 33 per ognuna
    assert counts.min() > 12 and counts.max() < 60
    short = GameSample(50, np.random.default_rng(0))
    for decision in decisions:
        short.add({**decision, "action": 0}, policy)
    assert len(short.finish(0.0, 0.95)) == 30


def test_pack_keeps_the_decisions_and_shrinks_them() -> None:
    state = np.zeros(1500, dtype=np.float16)
    state[::50] = 1.0
    decisions = [{"action": i % 3, "encoded": (state, np.arange(3), np.ones((3, 40), dtype=np.float16)), "gain": 0.1 * i} for i in range(20)]
    data = pack(decisions)
    assert len(data) < 20 * state.nbytes / 5
    for before, after in zip(decisions, unpack(data), strict=True):
        assert (after["action"], after["gain"]) == (before["action"], before["gain"])
        assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(after["encoded"], before["encoded"], strict=True))
    assert unpack(pack([])) == []


def test_update_in_groups_takes_the_same_step() -> None:
    torch.manual_seed(0)
    start = DecisionPolicy(CivEncoder(VOCABULARY), hidden=16, embedding=4).eval()
    wide = {**make_decision(options=(("Pottery", 1), ("Mining", 2), ("Agriculture", 3))), "action": 2}
    games = [([{**make_decision(opponent=[i] * 10), "action": i % 2}, wide], {"won": i % 3 == 0}) for i in range(20)]
    results = []
    for size in (3, 64):
        policy = copy.deepcopy(start)
        batch = build_batch(policy, start, (game for game in games), 0.95)
        torch.manual_seed(1)
        kl = update(policy, torch.optim.SGD(policy.parameters(), lr=0.1), batch, {**HYPER, "reference_weight": 0.1}, size)
        results.append((policy.state_dict(), kl["kl_maestro"]))
    (grouped, grouped_kl), (whole, whole_kl) = results
    assert grouped_kl == pytest.approx(whole_kl, abs=1e-5)
    assert all(torch.allclose(grouped[k], whole[k], atol=1e-5) for k in whole)
    assert any(not torch.allclose(whole[k], v, atol=1e-4) for k, v in start.state_dict().items())


def test_outcome_orders_victory_placement_and_elimination() -> None:
    defeat = {"survival": 0.1, "ranking": 0.2}

    def value(won: bool, score: int, best: int, turn: int) -> float:
        return outcome({"won": won, "me": [score, 1], "opp": [best, 1], "turn": turn}, 500, defeat)

    assert value(True, 0, 900, 200) == 1.0
    assert value(False, 450, 900, 300) == pytest.approx(0.2)
    assert value(False, 1200, 900, 501) == pytest.approx(0.3)
    assert value(False, 0, 900, 250) == pytest.approx(0.05) and value(False, 0, 900, 501) == pytest.approx(0.1)
    assert outcome({"won": False, "me": [0], "opp": [9], "turn": 250}, 500, {"survival": 0, "ranking": 0}) == 0.0


def test_build_batch_uses_the_outcome_of_the_game() -> None:
    torch.manual_seed(0)
    policy = DecisionPolicy(CivEncoder(VOCABULARY), hidden=16, embedding=4).eval()
    decisions = [{**make_decision(), "action": 1}]
    targets = [build_batch(policy, policy, [(decisions, result)], 0.95)["target"].item()
               for result in ({"won": False}, {"won": False, "outcome": 0.2}, {"won": True})]
    assert targets == pytest.approx([0.0, 0.2, 1.0])
