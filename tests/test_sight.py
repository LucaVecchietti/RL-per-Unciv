"""Vista del giocatore: mappa e rivali come ingressi delle reti."""

import base64
import pickle
import zlib

import numpy as np
import pytest
import torch

from src.agents.decision_policy import CityEncoder, CivEncoder, DecisionAgent, DecisionPolicy, UnitEncoder, collate
from src.agents.sight import HexConv, Look, SightNet, View, detach_views, look_of
from tests.test_decisions import VOCABULARY, make_build, make_decision, make_unit_decision
from train_decision_rl import build_batch, compact, pack, restore, sample_game, signals, train_domains, update

SIGHTED = {**VOCABULARY, "layers": [["explored", 1], ["food", 5]], "cards": ["force", "war"]}
HYPER = {"epochs": 1, "batch_size": 8, "clip": 0.2, "value_weight": 0.5, "reference_weight": 0.02, "max_grad_norm": 0.5}


def make_view(width: int = 5, height: int = 4, rivals: tuple = ((100, 1),), seed: int = 0) -> View:
    """Mappa tutta esplorata con cibo a caso."""
    grid = np.random.default_rng(seed).integers(0, 6, (2, height, width), dtype=np.uint8)
    grid[0] = 1
    return View.from_engine({"width": width, "height": height, "map": base64.b64encode(zlib.compress(grid.tobytes())).decode(),
                             "rivals": [list(r) for r in rivals]})


def sighted(encoder: type, decision: dict, **kwargs) -> tuple[DecisionPolicy, DecisionPolicy, dict]:
    """(rete cieca, la stessa che comincia a vedere, decisione con la vista)."""
    torch.manual_seed(0)
    old = DecisionPolicy(encoder(VOCABULARY), hidden=16, embedding=4).eval()
    decision = {**decision, "view": make_view(**kwargs), "at": 7, "cells": [i % 20 for i in range(len(decision["options"]))]}
    return old, old.extended(SIGHTED, sight=4), decision


def awaken(policy: DecisionPolicy) -> DecisionPolicy:
    """Dà un peso alla vista, come dopo un po' di addestramento."""
    torch.manual_seed(1)
    for head in (policy.sight.to_state, policy.sight.to_option):
        torch.nn.init.normal_(head.weight)
    return policy


@pytest.mark.parametrize("encoder, make", [(CivEncoder, make_decision), (CityEncoder, make_build), (UnitEncoder, make_unit_decision)])
def test_starting_to_see_does_not_change_the_choices(encoder: type, make) -> None:
    old, new, decision = sighted(encoder, make())
    assert old.sight is None and new.sight is not None
    for a, b in zip(old(*collate([old.encode(decision)])), new(*collate([new.encode(decision)]))):
        assert torch.allclose(a, b, atol=1e-5)


def test_the_map_and_the_rivals_matter_once_learned() -> None:
    _, new, decision = sighted(UnitEncoder, make_unit_decision())
    awaken(new)
    def scores(**change) -> torch.Tensor:
        return new(*collate([new.encode({**decision, **change})]))[0]
    base = scores()
    assert torch.allclose(base, scores(view=make_view()))
    assert not torch.allclose(base, scores(view=make_view(seed=1)))
    assert not torch.allclose(base, scores(view=make_view(rivals=((9000, 1),))))
    assert not torch.allclose(base, scores(cells=decision["cells"][::-1]))
    scores(view=make_view(rivals=()))  # nessun rivale conosciuto


def test_rivals_count_the_same_in_any_order() -> None:
    _, new, decision = sighted(CivEncoder, make_decision())
    awaken(new)
    first, second = ((100, 1), (5, 0), (700, 1)), ((700, 1), (100, 1), (5, 0))
    a, b = (new(*collate([new.encode({**decision, "view": make_view(rivals=r)})]))[0] for r in (first, second))
    assert torch.allclose(a, b, atol=1e-5)


def test_maps_of_different_sizes_do_not_disturb_each_other() -> None:
    """Decidere insieme a una mappa più grande dà lo stesso risultato che da soli."""
    _, new, decision = sighted(UnitEncoder, make_unit_decision())
    awaken(new)
    large = {**decision, "view": make_view(9, 8, ((3, 0), (4, 1)), seed=2), "at": 60}
    together = new(*collate([new.encode(decision), new.encode(large)]))[0]
    for row, alone in zip(together, (decision, large)):
        assert torch.allclose(row, new(*collate([new.encode(alone)]))[0][0], atol=1e-4)


def test_hex_convolution_reaches_only_the_six_neighbours() -> None:
    layer = HexConv(1, 1)
    torch.nn.init.ones_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    x = torch.zeros(1, 1, 5, 5)
    x[0, 0, 2, 2] = 1.0
    reached = {(int(c) - 2, int(r) - 2) for r, c in layer(x)[0, 0].nonzero()}  # (x, y) come nel gioco
    assert reached == {(0, 0), (1, 1), (1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1)}


def test_no_cell_means_no_local_information() -> None:
    net = SightNet([1.0, 5.0], 2, channels=4, hidden=8)
    torch.nn.init.ones_(net.to_option.weight)
    _, options = net([Look(make_view(), -1, np.array([3, -1]))], 3)
    assert options[0, 0].abs().sum() > 0
    assert options[0, 1:].abs().sum() == 0  # opzione senza casella e opzione inesistente


def test_saved_network_keeps_its_sight_and_a_new_layer_starts_unused(tmp_path) -> None:
    _, new, decision = sighted(UnitEncoder, make_unit_decision())
    awaken(new).save(tmp_path / "vista.pt")
    loaded = DecisionPolicy.load(tmp_path / "vista.pt")
    before = new(*collate([new.encode(decision)]))[0]
    assert torch.allclose(before, loaded(*collate([loaded.encode(decision)]))[0])
    richer = loaded.extended({**SIGHTED, "layers": [*SIGHTED["layers"], ["gold", 5]], "cards": [*SIGHTED["cards"], "human"]})
    grid = np.concatenate([decision["view"].grid(), np.full((1, 4, 5), 3, dtype=np.uint8)])
    view = View(5, 4, zlib.compress(grid.tobytes()), [[100, 1, 1]])
    assert torch.allclose(before, richer(*collate([richer.encode({**decision, "view": view})]))[0], atol=1e-5)


def test_same_starting_weights_at_every_start() -> None:
    """Un ciclo di RL interrotto riconosce le sue partite dall'impronta dei pesi."""
    first, second = (sighted(CivEncoder, make_decision())[1].state_dict() for _ in range(2))
    assert all(torch.equal(first[key], second[key]) for key in first)


def test_agent_asks_for_the_view_only_if_a_network_sees() -> None:
    old, new, decision = sighted(CivEncoder, make_decision())
    assert "view" not in DecisionAgent([old]).types
    agent = DecisionAgent([new])
    assert agent.types == [*new.encoder.types, "view"]
    assert agent.choose(decision) == DecisionAgent([old]).choose(decision)


def test_view_survives_storage_without_its_memo() -> None:
    view = make_view()
    view.memo[1] = (torch.zeros(1),)
    copy = pickle.loads(pickle.dumps(view))
    assert copy.memo == {} and np.array_equal(copy.grid(), view.grid()) and np.array_equal(copy.rivals, view.rivals)
    assert look_of({"options": [1]}) is None


def test_update_learns_from_views_shared_between_decisions() -> None:
    """Le decisioni di un turno condividono una vista, conservata una volta sola, e l'aggiornamento cambia anche la rete che guarda."""
    _, policy, decision = sighted(UnitEncoder, make_unit_decision())
    reference = policy.extended(SIGHTED)
    games = []
    for won in (True, False):
        turns = [make_view(seed=int(won)), make_view(7, 7, seed=5)]
        rows = [compact({**decision, "view": turns[i % 2], "action": i % len(decision["options"])}, policy) for i in range(12)]
        seen: list[View] = []
        rows = detach_views(sample_game(rows, policy, float(won), 0.95, 8, np.random.default_rng(0)), seen)
        assert len(seen) == 2 and all(isinstance(row["encoded"][3].view, int) for row in rows)
        assert restore(rows[0]["encoded"], seen)[3].view is seen[rows[0]["encoded"][3].view]
        games.append((rows, {"won": won}, seen))
    batch = build_batch(policy, reference, iter(games), 0.95)
    assert len(batch["views"]) == 4 and len(batch["rows"]) == 16
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    update(policy, torch.optim.Adam(policy.parameters(), lr=0.01), batch, HYPER)
    update(policy, torch.optim.Adam(policy.parameters(), lr=0.01), batch, HYPER)
    after = policy.state_dict()
    for key in ("sight.to_state.weight", "sight.stem.weight", "sight.cards.weight", "trunk.0.weight"):
        assert not torch.equal(before[key], after[key]), key


def test_networks_updated_together_all_learn_from_their_own_decisions() -> None:
    """Più reti aggiornate insieme: ognuna cambia, e ognuna riceve le decisioni del proprio ambito."""
    policies, packed, seen = {}, {}, []
    for encoder, make in [(CityEncoder, make_build), (UnitEncoder, make_unit_decision)]:
        _, policy, decision = sighted(encoder, make())
        policies[encoder.domain] = policy
        rows = [compact({**decision, "action": i % 2}, policy) for i in range(8)]
        packed[encoder.domain] = pack(detach_views(rows, seen))
    before = {d: p.sight.to_state.weight.clone() for d, p in policies.items()}
    optimizers = {d: torch.optim.Adam(p.parameters(), lr=0.01) for d, p in policies.items()}
    hyper = {**HYPER, "lambda": 0.95, "update_workers": 2, "update_threads": 1}
    distances = train_domains(policies, {d: p.extended(SIGHTED) for d, p in policies.items()}, optimizers, [(packed, {"won": True}, seen)], hyper)
    assert set(distances) == {"city", "unit"}
    assert all(not torch.equal(before[d], p.sight.to_state.weight) for d, p in policies.items())


def test_keeping_only_the_explored_part_changes_nothing() -> None:
    """Il ritaglio della parte esplorata dà gli stessi risultati della mappa intera, anche per le caselle ignote."""
    _, new, decision = sighted(UnitEncoder, make_unit_decision())
    awaken(new)
    grid = np.random.default_rng(3).integers(0, 6, (2, 9, 11), dtype=np.uint8)
    grid[0] = 0
    grid[0, 2:5, 6:9] = 1
    grid[0, 3, 7] = 0  # un buco nella parte esplorata
    grid[1] *= grid[0]
    whole = View(11, 9, zlib.compress(grid.tobytes()), [[100, 1]])
    part = View.from_engine({"width": 11, "height": 9, "map": base64.b64encode(zlib.compress(grid.tobytes())).decode(), "rivals": [[100, 1]]})
    assert (part.width, part.height) == (3, 3)
    seen, hole, unknown = 2 * 11 + 8, 3 * 11 + 7, 5
    cells = [[seen, hole, unknown, -1][i % 4] for i in range(len(decision["options"]))]
    a, b = (new(*collate([new.encode({**decision, "view": view, "at": 4 * 11 + 6, "cells": cells})])) for view in (whole, pickle.loads(pickle.dumps(part))))
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-5)


def test_signals_tell_whether_the_network_learns_and_uses_the_view() -> None:
    """Vista ancora muta: nessuna scelta dipende dalla mappa. Risvegliata sì. Le misure non cambiano la rete né lasciano gradienti."""
    _, policy, decision = sighted(UnitEncoder, make_unit_decision())
    reference = policy.extended(SIGHTED)
    games = []
    for won in (True, False):
        seen: list[View] = []
        rows = [compact({**decision, "view": make_view(seed=int(won)), "action": 0 if won else 1}, policy) for _ in range(8)]
        games.append((detach_views(rows, seen), {"won": won}, seen))
    hyper = {**HYPER, "reference_weight": 0.02, "measure_decisions": 100}
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    batch = build_batch(policy, reference, iter(games), 0.95)
    mute = signals(policy, batch, hyper, size=3)
    assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items())
    assert all(w.grad is None or not w.grad.any() for w in policy.parameters())
    assert mute["sight_use"] == pytest.approx(0.0, abs=1e-6) and mute["skill"] == pytest.approx(mute["skill_blind"], abs=1e-5)
    assert mute["brake"] == pytest.approx(0.0, abs=1e-5) and mute["push"] > 0.0  # uguale al maestro: il freno non tira
    assert 0.0 <= mute["entropy"] <= 1.0 + 1e-6 and -1.0 <= mute["agreement"] <= 1.0 + 1e-6

    awaken(policy)
    awake = signals(policy, build_batch(policy, reference, iter(games), 0.95), hyper, size=3)
    assert awake["sight_use"] > 0.0 and awake["brake"] > 0.0

    optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)
    for _ in range(20):
        update(policy, optimizer, build_batch(policy, reference, iter(games), 0.95), {**hyper, "reference_weight": 0.0})
    learned = signals(policy, build_batch(policy, reference, iter(games), 0.95), hyper)
    assert learned["skill"] > max(0.5, awake["skill"]) and learned["skill"] > learned["skill_blind"]  # l'esito si legge solo dalla mappa
    assert signals(policy, batch, HYPER) == {}
