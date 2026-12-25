"""Test della pubblicazione delle partite dal vivo (senza JVM)."""

import json
import sys

from src.envs.decision_game import DecisionGame
from src.utils.live_view import LiveView

RANKING = list(range(1, 11))
SNAPSHOT = {"turn": 5, "war": True, "me": RANKING, "opp": RANKING[::-1], "cities": [2, 3],
            "map": {"tiles": [[0, 0, "Hill", 1, "", 0, "", 0]], "cities": []}}
DECISION = {"turn": 4, "type": "tech", "options": [["Pottery", 1], ["Mining", 2]], "teacher": 0}


def read(folder):
    return json.loads((folder / "game_agent_0.json").read_text(encoding="utf-8"))


def test_publishes_state_decisions_and_outcome(tmp_path):
    view = LiveView(tmp_path, "agent_0", "agent", 0.0)
    view.start(7, "Prince", "Rome", 500)
    view.decision(DECISION, 1)
    view.snapshot(SNAPSHOT)
    view.snapshot(SNAPSHOT)
    state = read(tmp_path)
    assert (state["turn"], state["me"]["score"], state["me"]["techs"], state["me"]["cities"]) == (5, 1, 9, 2)
    assert state["opp"]["cities"] == 3 and state["outcome"] is None and len(state["history"]) == 1
    assert state["decisions"] == [{"turn": 4, "type": "tech", "choice": "Mining", "teacher": "Pottery"}]
    view.finish({"winner": "India", "won": True, "me": RANKING, "opp": RANKING})
    assert read(tmp_path)["outcome"] == "win"
    view.start(8, "Prince", "Rome", 500)
    view.snapshot(SNAPSHOT)
    assert read(tmp_path)["decisions"] == [] and read(tmp_path)["outcome"] is None


def test_write_errors_do_not_stop_the_game(tmp_path, monkeypatch):
    view = LiveView(tmp_path, "agent_0", "agent", 0.0)
    view.start(7, "Prince", "Rome", 500)
    monkeypatch.setattr("os.replace", lambda *a: (_ for _ in ()).throw(PermissionError()))
    view.snapshot(SNAPSHOT)


def test_game_feeds_live_view_and_answers_engine(tmp_path):
    script = tmp_path / "engine.py"
    script.write_text("import sys, json\nprint('READY', flush=True)\np = sys.stdin.readline().split()\n"
                      f"print('M ' + json.dumps({SNAPSHOT!r}), flush=True)\ngo = sys.stdin.readline().strip()\n"
                      "print('E ' + json.dumps({'winner': '', 'won': False, 'me': [2], 'opp': [1], "
                      "'go': go, 'every': p[6]}), flush=True)\n")
    game = DecisionGame("unused", timeout=5)
    game._command = [sys.executable, str(script)]
    try:
        _, result = game.play("Prince", 1, "Rome", 10, live=LiveView(tmp_path, "agent_0", "agent", 0.0), live_turns=5)
    finally:
        game.close()
    assert (result["go"], result["every"]) == ("go", "5")
    assert read(tmp_path)["outcome"] == "ahead"
