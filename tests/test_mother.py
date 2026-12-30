"""Test della rete madre (senza JVM)."""

import numpy as np
import pytest
import torch

from src.agents.decision_policy import CityEncoder, CivEncoder, DecisionPolicy, collate
from src.agents.mother import Mother, Question
from tests.test_decisions import VOCABULARY, make_build, make_decision
from train_mother import Trials, correlation, fit, foresee, followed, gain, lessons, staircase, votes

HYPER = {"epochs": 40, "patience": 40, "batch_size": 64, "learning_rate": 0.005, "weight_decay": 0.0, "limit": 0.2}


def state(value, **others):
    return {"ended": False, "values": {"civ": value, **others}}


def test_features_lead_to_the_same_answers():
    policy = DecisionPolicy(CivEncoder(VOCABULARY), 16, 4)
    states, ids, features, mask = collate([policy.encode(make_decision())])
    hidden, options = policy.features(states, ids, features)
    logits, value = policy(states, ids, features, mask)
    assert torch.allclose(policy.scorer[1:](options)[..., 0], logits) and torch.allclose(policy.value(hidden)[:, 0], value)


def test_mother_votes_every_option_of_every_network(tmp_path):
    policies = [DecisionPolicy(kind(VOCABULARY), 16, 4) for kind in (CivEncoder, CityEncoder)]
    mother = Mother(["civ", "city"], ["tech:Mining"], 16, 8, 4).eval()
    recent = mother.remember([("tech", "Boh"), ("tech", "Mining")], 3)
    assert recent.tolist() == [0, 1, 0]
    questions = [mother.ask(p, [p.encode(d)], recent[None]) for p, d in zip(policies, (make_decision(), make_build()))]
    scores = [mother(q) for q in questions]
    assert [s.shape for s in scores] == [(1, 2), (1, len(make_build()["options"]))]
    mother.save(tmp_path / "mother.pt")
    assert torch.equal(Mother.load(tmp_path / "mother.pt")(questions[1]), scores[1])
    assert not torch.equal(mother(questions[0]._replace(recent=torch.zeros(1, 3, dtype=torch.long))), scores[0])


def test_gain_compares_the_same_estimates_or_the_outcome():
    assert gain(state(0.4, city=0.9), state(0.5)) == pytest.approx(0.1)
    assert gain(state(0.4), {"ended": True, "won": True}) == pytest.approx(0.6)
    assert gain({"ended": True, "won": True}, {"ended": True, "won": True}) == 0
    assert gain(state(0.4), {"ended": False, "values": {"city": 0.5}}) is None


def test_a_lucky_reference_does_not_condemn_every_alternative():
    assert lessons([-0.1, -0.1, -0.1]) == pytest.approx([-0.1 / 3] * 3)
    assert lessons([0.0, 0.0, 0.4])[2] == pytest.approx(0.4)
    assert lessons([0.2]) == [0.2]


def make_trials(n, signal, seed=0):
    generator = torch.Generator().manual_seed(seed)
    options = torch.randn(n, 2, 6, generator=generator)
    real = signal * 0.05 * (options[:, 1, 0] - options[:, 0, 0]) + 0.03 * torch.randn(n, generator=generator)
    return Trials(torch.arange(n) % 2, torch.randn(n, 6, generator=generator), options, torch.zeros(n, 3, dtype=torch.long), real, real, torch.zeros(n), torch.arange(n) // 10)


def test_mother_learns_which_choice_was_better():
    torch.manual_seed(0)
    trials, mother = make_trials(1200, 1.0), Mother(["civ", "city"], [], 6, 16, 4)
    train, valid, unseen = torch.arange(800), torch.arange(800, 1000), torch.arange(1000, 1200)
    assert fit(mother, trials, train, valid, HYPER) > 0
    vote = votes(mother, trials, unseen).detach().numpy()
    mean, error = followed(vote, trials.gain[unseen].numpy(), trials.game[unseen].numpy(), 0.25)
    assert mean > 0.04 and 0 < error < mean


def test_mother_does_not_pretend_to_know_when_choices_do_not_matter():
    torch.manual_seed(0)
    trials, mother = make_trials(1200, 0.0), Mother(["civ", "city"], [], 6, 16, 4)
    fit(mother, trials, torch.arange(800), torch.arange(800, 1000), HYPER)
    unseen = torch.arange(1000, 1200)
    mean, error = followed(votes(mother, trials, unseen).detach().numpy(), trials.gain[unseen].numpy(), trials.game[unseen].numpy(), 0.25)
    assert abs(mean) < 3 * error


def test_followed_counts_only_the_strongest_votes():
    vote, real = np.array([3.0, 2.0, -1.0, -2.0]), np.array([0.1, 0.3, -0.5, -0.5])
    assert followed(vote, real, np.array([0, 1, 2, 3]), 0.5)[0] == pytest.approx(0.2)


def test_each_step_ahead_learns_from_the_trials_that_reached_it():
    nan = float("nan")
    result = np.array(staircase([[0.2, nan], [0.0, 0.3], [0.0, nan]]))
    assert result[:, 0] == pytest.approx(lessons([0.2, 0.0, 0.0])) and result[1, 1] == pytest.approx(0.3)
    assert np.isnan(result[[0, 2], 1]).all()


def test_mother_learns_several_steps_with_missing_measures(tmp_path):
    torch.manual_seed(0)
    trials = make_trials(1200, 1.0)
    far = 4 * trials.gain
    far[::2] = float("nan")
    both = torch.stack([trials.gain, far], 1)
    trials = trials._replace(gain=both, lesson=both)
    mother = Mother(["civ", "city"], [], 6, 16, 4, horizons=(10, 80))
    assert fit(mother, trials, torch.arange(800), torch.arange(800, 1000), HYPER) > 0
    assert mother.scale[1] > 2 * mother.scale[0]
    unseen = torch.arange(1000, 1200)
    steps = foresee(mother, trials, unseen).detach()
    assert steps.shape == (200, 2) and torch.allclose(steps.mean(1), votes(mother, trials, unseen))
    assert all(correlation(steps[:, i].numpy(), trials.gain[unseen, 0].numpy()) > 0.6 for i in range(2))
    mother.save(tmp_path / "mother.pt")
    assert torch.equal(Mother.load(tmp_path / "mother.pt").scale, mother.scale)
