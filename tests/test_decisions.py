"""Test di protocollo, codifica e rete delle decisioni (senza JVM)."""

import gc
import sys
import weakref

import pytest
import numpy as np
import torch

from src.agents.decision_policy import (ArmyEncoder, BuyEncoder, CityEncoder, CivEncoder, DecisionAgent, DecisionPolicy, GovernEncoder, MinorEncoder,
                                        ManageEncoder, UnitEncoder, collate)
from src.envs.decision_game import DecisionGame, EngineError
from src.utils.game_pool import run_games

VOCABULARY = {"techs": [["Agriculture", 0], ["Pottery", 1], ["Mining", 1]], "policies": [["Liberty", 0], ["Honor", 0]],
              "buildings": ["Granary", "Walls"], "units": ["Worker"], "perpetual": ["Science"],
              "improvements": ["Farm", "Repair"], "promotions": ["Shock I"], "beliefs": ["Desert Folklore"]}


def make_decision(kind="tech", options=(("Pottery", 22), ("Mining", 30)), opponent=None):
    return {"type": kind, "turn": 5, "era": 0, "cities": 1, "war": False, "known": opponent is not None,
            "me": [4, 0, 0, 0, 0, 0, 28, -9, 1, 0], "opp": opponent, "income": [5, 3, 5, 6, -2, 0],
            "culture": [6, 15, 0], "techs": ["Agriculture"], "policies": [], "options": [list(o) for o in options],
            "teacher": 0}


FAKE_ENGINE = r'''
import sys, json
print("Loaded rulesets"); print("READY", flush=True)
for line in sys.stdin:
    p = line.split()
    if p[0] == "vocab": print('V {"techs": [], "policies": []}', flush=True)
    elif p[0] == "play" and p[2] == "13": print("error boom", flush=True)
    elif p[0] == "play" and p[2] == "14": sys.exit(1)
    elif p[0] == "play" and p[2] == "15":
        import time; time.sleep(60)
    elif p[0] == "play" and p[2] == "16":
        print('M {"turn": 10}', flush=True)
        print('E {"heard": %s, "every": %s}' % (json.dumps([l.strip() for l in iter(sys.stdin.readline, "go\n")]), p[6]), flush=True)
    elif p[0] == "resume": print('E {"until": %s, "types": "%s"}' % (p[2], p[3]), flush=True)
    elif p[0] == "play" and p[5] == "-":
        print('D {"type": "tech", "teacher": 1}'); print('E {"won": true}', flush=True)
    elif p[0] == "play":
        print('Q {"type": "tech", "teacher": 1}', flush=True)
        print('E {"won": false, "answer": "%s"}' % sys.stdin.readline().strip(), flush=True)
'''


@pytest.fixture
def game(tmp_path):
    script = tmp_path / "engine.py"
    script.write_text(FAKE_ENGINE)
    instance = DecisionGame("unused", timeout=5)
    instance._command = [sys.executable, str(script)]
    yield instance
    instance.close()


def test_recording_returns_decisions_and_result(game):
    decisions, result = game.play("Prince", 1, "Rome", 10)
    assert decisions == [{"type": "tech", "teacher": 1}]
    assert result == {"won": True}


def test_agent_answer_reaches_engine(game):
    decisions, result = game.play("Prince", 1, "Rome", 10, ["tech"], lambda decision: 3)
    assert result["answer"] == "act 3"
    assert decisions[0]["action"] == 3


def test_keep_reduces_or_drops_decisions_after_the_answer(game):
    kept, _ = game.play("Prince", 1, "Rome", 10, ["tech"], lambda decision: 3, keep=lambda d: {"only": d["action"]})
    dropped, _ = game.play("Prince", 1, "Rome", 10, ["tech"], lambda decision: 3, keep=lambda d: None)
    assert kept == [{"only": 3}] and dropped == []


@pytest.mark.parametrize("seed", [13, 14])
def test_engine_failure_raises_then_recovers(game, seed):
    with pytest.raises(EngineError):
        game.play("Prince", seed, "Rome", 10)
    assert game.play("Prince", 1, "Rome", 10)[1] == {"won": True}


def test_silent_engine_times_out(game):
    game._timeout = 1
    with pytest.raises(EngineError):
        game.play("Prince", 15, "Rome", 10)


def test_game_can_be_saved_at_a_turn_and_resumed(game, tmp_path):
    path = tmp_path / "turno.sav"
    asked = []
    _, result = game.play("Prince", 16, "Rome", 50, ["tech"], lambda _: 0, save=lambda turn: asked.append(turn) or path, save_turns=10)
    assert asked == [10] and result == {"heard": [f"save {path.resolve()}"], "every": 10}
    assert game.play("Prince", 16, "Rome", 50, ["tech"], lambda _: 0, save=lambda turn: None, save_turns=10)[1]["heard"] == []
    assert game.resume(path, 30, ["tech", "unit"], lambda _: 0)[1] == {"until": 30, "types": "tech,unit"}


def test_types_and_choose_go_together(game):
    with pytest.raises(ValueError):
        game.play("Prince", 1, "Rome", 10, ["tech"])


def test_pool_skips_only_failed_games(monkeypatch):
    class Fake:
        def close(self):
            pass

    monkeypatch.setattr(DecisionGame, "from_config", classmethod(lambda cls, config: Fake()))

    def task(game, seed):
        if seed == 2:
            raise EngineError("boom")
        return {"seed": seed}

    assert dict(run_games({}, [1, 2, 3], task, 2)) == {1: {"seed": 1}, 3: {"seed": 3}}


def test_encoder_handles_unknown_and_known_opponent():
    encoder = CivEncoder(VOCABULARY)
    for opponent in (None, [1] * 10):
        state, ids, features = encoder.encode(make_decision(opponent=opponent))
        assert state.shape == (encoder.state_size,)
        assert ids.tolist() == [1, 2]
        assert features.shape == (2, 2)
    with pytest.raises(ValueError):
        encoder.encode(make_decision(kind="altro"))


def test_padding_does_not_change_scores_and_is_never_chosen():
    encoder = CivEncoder(VOCABULARY)
    policy = DecisionPolicy(encoder, hidden=16, embedding=4).eval()
    small = encoder.encode(make_decision())
    large = encoder.encode(make_decision(options=(("Pottery", 1), ("Mining", 2), ("Agriculture", 3))))
    alone, _ = policy(*collate([small]))
    together, _ = policy(*collate([small, large]))
    assert torch.allclose(alone[0], together[0, :2], atol=1e-5)
    assert together[0, 2] < -1e8


def test_policy_can_imitate_and_survives_saving(tmp_path):
    torch.manual_seed(0)
    encoder = CivEncoder(VOCABULARY)
    policy = DecisionPolicy(encoder, hidden=16, embedding=4)
    decisions = [make_decision(), make_decision("policy", (("Liberty", 0), ("Honor", 0)))]
    batch, target = collate([encoder.encode(d) for d in decisions]), torch.tensor([1, 0])
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)
    for _ in range(100):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(policy(*batch)[0], target).backward()
        optimizer.step()
    policy.save(tmp_path / "p.pt")
    loaded = DecisionPolicy.load(tmp_path / "p.pt")
    assert [loaded.choose(d) for d in decisions] == [1, 0]


def make_build(teacher=0):
    options = [["Granary", 60, 5, 0, 0, 0, 0, 0] + [0.0, 2.0] + [0.0] * 5, ["Worker", 70, 6, 4] + [0] * 11,
               ["Science", 0, 0, 5] + [0] * 11]
    return {**make_decision("build", ()), "options": options, "teacher": teacher,
            "city": {"name": "Delhi", "stats": [1.0] * 7, "numbers": [3] * 17, "buildings": ["Walls"],
                     "elsewhere": ["Worker"]}}


def test_city_encoder_describes_city_and_options():
    encoder = CityEncoder(VOCABULARY)
    state, ids, features = encoder.encode(make_build())
    assert state.shape == (encoder.state_size,) and ids.tolist() == [0, 2, 3]
    assert features.shape == (3, encoder.option_features)
    assert features[:, -1].tolist() == [0.0, 1.0, 0.0]            # in costruzione altrove
    assert features[:, -7:-1].argmax(axis=1).tolist() == [0, 4, 5]  # genere


def test_agent_routes_each_decision_to_its_network(tmp_path):
    for encoder in (CivEncoder, CityEncoder):
        DecisionPolicy(encoder(VOCABULARY), hidden=16, embedding=4).save(tmp_path / f"{encoder.domain}.pt")
    agent = DecisionAgent.load([tmp_path / "civ.pt", tmp_path / "city.pt"])
    assert agent.types == ["tech", "freetech", "policy", "build"]
    assert agent.choose(make_build()) in range(3) and agent.choose(make_decision()) in range(2)
    with pytest.raises(ValueError):
        DecisionAgent.load([tmp_path / "civ.pt", tmp_path / "civ.pt"])


def test_networks_saved_before_domains_existed_still_load(tmp_path):
    DecisionPolicy(CivEncoder(VOCABULARY), hidden=16, embedding=4).save(tmp_path / "p.pt")
    data = torch.load(tmp_path / "p.pt", weights_only=True)
    del data["domain"]
    torch.save(data, tmp_path / "p.pt")
    assert DecisionPolicy.load(tmp_path / "p.pt").encoder.domain == "civ"


def make_purchase(kind="buygold", places=((3,) * 19,)):
    options = [["Nothing", -1, 7] + [0] * 17, ["Granary", 0, 0, 50, 1] + [0] * 8 + [0.0, 2.0] + [0.0] * 5,
               ["Tile", 0, 6, 100, 0, 0, 0, 0, 0, 0, 2, 3, 1] + [1.0] * 7]
    return {**make_decision(kind, ()), "options": options, "reserves": [200, 400, 2, 1, 0, 0],
            "religion": [3, 1, 2, 0, 0, 0, 1, 0, 50],
            "places": [list(p) for p in places]}


def test_buy_encoder_describes_purchases():
    encoder = BuyEncoder(VOCABULARY)
    state, ids, features = encoder.encode(make_purchase())
    assert state.shape == (encoder.state_size,) and ids.tolist() == [0 + len(encoder.index) - 2, 0, len(encoder.index) - 1]
    assert features.shape == (3, encoder.option_features)
    assert features[:, 0].tolist() == [0.0, 0.25, 0.5]              # costo rispetto all'oro disponibile
    assert features[:, 1].tolist() == [0.0, 1.0, 0.0]               # già in costruzione
    assert features[0, -19:].tolist() == [0.0] * 19                 # "non comprare" non ha città
    assert (features[1:, -19:] > 0).all()
    assert encoder.encode(make_purchase("buyfaith"))[2][:, 0].tolist() == [0.0, 0.125, 0.25]


def test_buy_network_scores_every_purchase():
    policy = DecisionPolicy(BuyEncoder(VOCABULARY), hidden=16, embedding=4).eval()
    assert policy.choose(make_purchase()) in range(3)


def test_pool_frees_finished_games(monkeypatch):
    class Fake:
        def close(self):
            pass

    class Result(dict):
        pass

    monkeypatch.setattr(DecisionGame, "from_config", classmethod(lambda cls, config: Fake()))
    seen = []
    for _, result in run_games({}, range(20), lambda game, seed: Result(seed=seed), 2):
        seen.append(weakref.ref(result))
        del result
        gc.collect()
    assert sum(ref() is not None for ref in seen) == 0
    assert len(seen) == 20


def make_management(kind, options, place=None, places=()):
    return {**make_decision(kind, ()), "options": options, "world": [3, 1, 0, 1, 900, 0], "place": place,
            "places": [list(p) for p in places]}


def test_manage_encoder_handles_each_kind_of_decision():
    encoder = ManageEncoder(VOCABULARY)
    settler = make_management("settler", [["Nothing", -1], ["Worker", 0, 80, 6]], places=[[4] * 19])
    focus = make_management("focus", [["NoFocus", -1, 1, 0] + [2.0] * 7, ["GoldFocus", -1, 0, 1] + [3.0] * 7], place=[5] * 19)
    for decision in (settler, focus):
        state, ids, features = encoder.encode(decision)
        assert state.shape == (encoder.state_size,) and features.shape == (2, encoder.option_features)
    _, _, features = encoder.encode(settler)
    assert not features[0, :-7].any() and (features[1, ManageEncoder._numbers:-7] > 0).all()  # solo la seconda opzione ha una città
    assert DecisionPolicy(encoder, hidden=16, embedding=4).eval().choose(focus) in range(2)


def make_unit_decision():
    here = [0, 0, 5] + [1] * 17
    none, second = [0] * 18, [0, 1] + [0] * 16  # scopi: solo lo spostamento è il primo passo verso il secondo
    options = [["Skip", *here, *none], ["Move", 1, 1, 9, *[1] * 17, *second],
               ["Attack", *here, *none, 30, 12, 60, 100, 0, 0, 1, 0], ["Farm", *here, *none, 6, 1, 0, 0]]
    return {**{k: v for k, v in make_decision("unit", ()).items() if k not in ("techs", "policies")},
            "options": options, "unit": "Worker", "unit_numbers": [100, 2] + [0] * 18 + here}


def test_unit_encoder_compares_each_tile_with_the_current_one():
    encoder = UnitEncoder(VOCABULARY)
    state, ids, features = encoder.encode(make_unit_decision())
    assert state.shape == (encoder.state_size,) and features.shape == (4, encoder.option_features)
    assert len(set(ids.tolist())) == 4 and len(set(encoder.index.values())) == len(encoder.index)  # "Repair" compare in due elenchi
    purposes, own, change = features[:, 20:38], features[:, 38:46], features[:, 46:]
    assert not change[0].any() and change[1, 2] > 0 and not change[1, 3:].any()
    assert purposes[1].tolist() == second_purpose_only() and not purposes[[0, 2, 3]].any()  # a scala piena, non compressi
    assert (own[2, :4] > 0).all() and not own[1].any()
    assert DecisionPolicy(encoder, hidden=16, embedding=4).eval().choose(make_unit_decision()) in range(4)


def second_purpose_only():
    return [0.0, 1.0] + [0.0] * 16


def test_manage_encoder_keeps_small_counts_apart():
    encoder = ManageEncoder(VOCABULARY)
    free, busy = (make_management("settler", [["Nothing", -1], ["Worker", 0, 80, 6, waiting]], places=[[4] * 19]) for waiting in (0, 1))
    difference = np.abs(encoder.encode(free)[2] - encoder.encode(busy)[2])
    assert difference.max() >= 0.5  # "nessun colono in giro" contro "uno" decide la scelta


def test_live_view_accepts_a_missing_teacher():
    from src.utils.live_view import LiveView
    view = LiveView.__new__(LiveView)
    view._state = {"decisions": []}
    view.decision({"turn": 3, "type": "unit", "options": [["Skip"], ["Move"]], "teacher": -1}, 0)
    assert view._state["decisions"][0]["teacher"] == "Skip"


def test_army_encoder_handles_each_kind_of_decision():
    encoder = ArmyEncoder(VOCABULARY)
    for decision in (make_management("promote", [["Shock I", -1, 90, 20, 0, 1]]),
                     make_management("upgrade", [["Nothing", -1], ["Worker", -1, 80, 200, 8, 14, 0, 0, 100, 1]]),
                     make_management("bombard", [["Nothing", -1], ["Attack", -1, 30, 80, 0, 0, 2, 1]], place=[5] * 19)):
        state, ids, features = encoder.encode(decision)
        assert state.shape == (encoder.state_size,)
        assert features.shape == (len(decision["options"]), encoder.option_features)


def test_govern_encoder_handles_each_kind_of_decision():
    encoder = GovernEncoder(VOCABULARY)
    proposals = make_management("diplo", [["Nothing", -1, 1] + [0] * 33, ["DeclareWar", -1, 0] + [2] * 33])
    for decision in (proposals, make_management("belief", [["Desert Folklore", -1, 1, 3.5]]),
                     make_management("greatperson", [["Worker", -1, 1, 0]]),
                     make_management("answer", [["Refuse", -1, 0], ["Accept", -1, 1], ["DoNotAttackUs", -1, 0]])):
        state, _, features = encoder.encode(decision)
        assert state.shape == (encoder.state_size,)
        assert features.shape == (len(decision["options"]), encoder.option_features)
    assert encoder.encode(proposals)[2][1, 1:34].all()  # nessun numero perso


def test_minor_encoder_handles_each_kind_of_decision():
    encoder = MinorEncoder(VOCABULARY)
    gift = make_management("citystate", [["Nothing", -1, 0] + [0] * 24, ["Gift500", -1, 1] + [2] * 24])
    for decision in (gift, make_management("spy", [["Stay", -1, 1, 1, 0], ["MoveSpy", -1, 0] + [1] * 13]),
                     make_management("coup", [["Nothing", -1, 1] + [1] * 24, ["Coup", -1, 0] + [1] * 24])):
        state, _, features = encoder.encode(decision)
        assert state.shape == (encoder.state_size,)
        assert features.shape == (len(decision["options"]), encoder.option_features)
    assert encoder.encode(gift)[2][1, :25].all()  # nessun numero perso


def test_scenario_reaches_the_engine(game, monkeypatch):
    from src.utils.scenarios import Scenario
    sent, original = [], game._send
    monkeypatch.setattr(game, "_send", lambda line: (sent.append(line), original(line)))
    game.play("Prince", 1, "", 10, scenario=Scenario("The Huns", ("Rome", "Siam"), "Inner Sea", "Small"))
    assert sent[0] == "play Prince 1 Rome,Siam 10 - 0 The_Huns Inner_Sea Small"


def test_extended_network_sees_the_setting_without_changing_its_choices():
    torch.manual_seed(0)
    setting = {"world": [3, 1, 0, 1, 900, 0], "nation": "Siam"}
    vocabulary = {**VOCABULARY, "nations": ["India", "Siam"]}
    cases = [(CivEncoder, make_decision()), (CityEncoder, make_build()), (BuyEncoder, make_purchase()),
             (ManageEncoder, make_management("annex", [["Nothing", -1], ["Annex", -1]], place=[5] * 19)),
             (UnitEncoder, make_unit_decision())]
    for encoder, decision in cases:
        old = DecisionPolicy(encoder(VOCABULARY), hidden=16, embedding=4).eval()
        new = old.extended(vocabulary)
        assert new.encoder.state_size == old.encoder.state_size + 8
        decision = {**decision, **setting}
        before, after = (p(*collate([p.encoder.encode(decision)]))[0] for p in (old, new))
        assert torch.allclose(before, after, atol=1e-5)
        assert new.encoder.encode(decision)[0][-2:].tolist() == [0.0, 1.0]
        assert new.extended(vocabulary).encoder.state_size == new.encoder.state_size


def test_line_cut_by_a_dead_engine_is_an_engine_error(tmp_path):
    """La JVM può morire mentre scrive: la riga tronca non va letta, così la partita viene ritentata."""
    script = tmp_path / "engine.py"
    script.write_text("import sys\nprint('READY', flush=True)\nsys.stdin.readline()\nsys.stdout.write('Q {\"type\": \"te')\nsys.stdout.flush()\n",
                      encoding="utf-8")
    game = DecisionGame("unused.jar")
    game._command = [sys.executable, str(script)]
    with pytest.raises(EngineError):
        game.play("Prince", 1, "Rome", 10, ["tech"], lambda _: 0)
    assert game._process is None


def test_garbled_line_is_an_engine_error(tmp_path, capsys) -> None:
    """Una riga completa ma illeggibile non ferma le altre partite, e resta visibile per capirne la causa."""
    script = tmp_path / "engine.py"
    script.write_text("import sys\nprint('READY', flush=True)\nsys.stdin.readline()\nprint('Q {\"type\": \"te', flush=True)\nsys.stdin.readline()\n",
                      encoding="utf-8")
    game = DecisionGame("unused.jar")
    game._command = [sys.executable, str(script)]
    with pytest.raises(EngineError):
        game.play("Prince", 1, "Rome", 10, ["tech"], lambda _: 0)
    assert game._process is None
    assert "illeggibile" in capsys.readouterr().out


def test_policy_skips_options_it_never_knew() -> None:
    """Un'opzione di un'altra versione del gioco non blocca la partita e non viene mai scelta."""
    policy = DecisionPolicy(CivEncoder(VOCABULARY), hidden=16, embedding=4).eval()
    known = make_decision(options=(("Pottery", 1), ("Mining", 2)))
    mixed = {**known, "options": [["Novità", 1], *known["options"]]}
    assert policy.choose({**mixed, "teacher": 1}) == policy.choose({**mixed, "teacher": -1}) == policy.choose(known) + 1
    assert policy.choose({**mixed, "teacher": 0}) == 0  # l'automazione vuole la novità: decide lei
    assert policy.choose({**known, "options": [["Novità", 1], ["Altra", 2]], "teacher": 1}) == 1


def test_new_names_start_like_what_they_replace():
    """Una mod aggiunge voci in mezzo agli elenchi: quelle di prima restano uguali, le nuove copiano la voce sostituita."""
    torch.manual_seed(0)
    base, extra = VOCABULARY["buildings"][0], "Edificio della mod"
    old = DecisionPolicy(CityEncoder(VOCABULARY), hidden=16, embedding=4).eval()
    new = old.extended({**VOCABULARY, "buildings": [*VOCABULARY["buildings"], extra], "techs": [*VOCABULARY["techs"], ["Tecnica", 1]],
                        "similar": {extra: base}})
    decision = make_build()
    known = new(*collate([new.encoder.encode(decision)]))[0]
    assert torch.allclose(old(*collate([old.encoder.encode(decision)]))[0], known, atol=1e-5)

    def renamed(value):
        return extra if value == base else [renamed(v) for v in value] if isinstance(value, list) else (
            {k: renamed(v) for k, v in value.items()} if isinstance(value, dict) else value)
    assert any(option[0] == base for option in decision["options"])
    assert torch.allclose(known, new(*collate([new.encoder.encode(renamed(decision))]))[0], atol=1e-5)
    assert "similar" not in new.encoder.vocabulary


def test_extended_network_sees_the_victories_without_changing_its_choices() -> None:
    """Turni rimasti e avanzamento partono a peso zero; con un motore più vecchio, che non li dice, valgono zero."""
    torch.manual_seed(0)
    setting = {"world": [3, 1, 0, 1, 900, 0], "nation": "Siam"}
    nations = {**VOCABULARY, "nations": ["India", "Siam"]}
    victory = [1, 250, 0.5, 0.75, 0.25, 0]
    for start in (nations, VOCABULARY):
        for encoder, decision in [(CivEncoder, make_decision()), (CityEncoder, make_build()), (UnitEncoder, make_unit_decision())]:
            old = DecisionPolicy(encoder(start), hidden=16, embedding=4).eval()
            new = old.extended({**nations, "victories": ["Scientific", "Time"]})
            decision = {**decision, **setting}
            told = {**decision, "victory": victory}
            before = old(*collate([old.encoder.encode(decision)]))
            for case in (decision, told):
                for a, b in zip(before, new(*collate([new.encoder.encode(case)]))):
                    assert torch.allclose(a, b, atol=1e-5)
            assert new.encoder.encode(told)[0][-8:].tolist() == [0.0, 1.0, 1.0, 0.5, 0.5, 0.75, 0.25, 0.0]
            assert new.encoder.encode(decision)[0][-6:].tolist() == [0.0] * 6
            assert told["victory"] == victory


def test_learned_victory_weights_survive_a_new_nation() -> None:
    """Aggiungere una civiltà sposta le posizioni dello stato, non ciò che la rete ha imparato sulle vittorie."""
    torch.manual_seed(0)
    vocabulary = {**VOCABULARY, "nations": ["India", "Siam"], "victories": ["Time"]}
    old = DecisionPolicy(CivEncoder(vocabulary), hidden=16, embedding=4).eval()
    new = old.extended({**vocabulary, "nations": ["India", "Siam", "Illyria"]})
    decision = {**make_decision(), "world": [3, 1, 0, 1, 900, 0], "nation": "Siam", "victory": [1, 100, 0.9, 1.0]}
    for a, b in zip(old(*collate([old.encoder.encode(decision)])), new(*collate([new.encoder.encode(decision)]))):
        assert torch.allclose(a, b, atol=1e-5)


def test_extended_network_sees_the_threat_without_changing_its_choices() -> None:
    """La minaccia parte a peso zero e sta in fondo allo stato, senza spostare ciò che la rete sa sulle vittorie."""
    torch.manual_seed(0)
    vocabulary = {**VOCABULARY, "nations": ["India", "Siam"], "victories": ["Time"]}
    setting = {"world": [3, 1, 0, 1, 900, 0], "nation": "Siam", "victory": [1, 100, 0.9, 1.0]}
    for encoder, decision in [(CivEncoder, make_decision()), (CityEncoder, make_build()), (UnitEncoder, make_unit_decision())]:
        old = DecisionPolicy(encoder(vocabulary), hidden=16, embedding=4).eval()
        new = old.extended({**vocabulary, "nations": ["India", "Siam", "Illyria"], "threats": ["strongest", "enemies"]})
        decision = {**decision, **setting}
        told = {**decision, "threat": [1.5, 2]}
        before = old(*collate([old.encoder.encode(decision)]))
        for case in (decision, told):
            for a, b in zip(before, new(*collate([new.encoder.encode(case)]))):
                assert torch.allclose(a, b, atol=1e-5)
        assert new.encoder.encode(decision)[0][-2:].tolist() == [0.0, 0.0]
        assert new.encoder.encode(told)[0][-2:] == pytest.approx(np.log1p([1.5, 2]) / 5)


def test_learned_threat_weights_survive_a_new_nation() -> None:
    """Aggiungere una civiltà non sposta ciò che la rete ha imparato sulla minaccia."""
    torch.manual_seed(0)
    vocabulary = {**VOCABULARY, "nations": ["India", "Siam"], "victories": ["Time"], "threats": ["strongest", "enemies"]}
    old = DecisionPolicy(CivEncoder(vocabulary), hidden=16, embedding=4).eval()
    new = old.extended({**vocabulary, "nations": ["India", "Siam", "Illyria"]})
    decision = {**make_decision(), "world": [3, 1, 0, 1, 900, 0], "nation": "Siam", "victory": [1, 100, 0.9, 1.0], "threat": [1.5, 2]}
    for a, b in zip(old(*collate([old.encoder.encode(decision)])), new(*collate([new.encoder.encode(decision)]))):
        assert torch.allclose(a, b, atol=1e-5)
