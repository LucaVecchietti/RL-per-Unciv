"""Un turno su una copia della partita, con un motore finto."""

import sys

import pytest

from src.envs.decision_game import DecisionGame, EngineError

ENGINE = '''import sys, pathlib
print("READY", flush=True)
_, source, target, nation, types = sys.stdin.readline().split()
if nation != "Holy_Roman_Empire":
    print("error IllegalStateException: non è il turno", flush=True)
    sys.exit()
print('Q {"type": "tech", "options": [["Pottery", 1], ["Mining", 2]], "teacher": 0}', flush=True)
answer = sys.stdin.readline().strip()
pathlib.Path(target).write_text(pathlib.Path(source).read_text() + answer + types)
print('E {"turn": 7, "next_turn": 7, "next": "India"}', flush=True)
'''


@pytest.fixture
def game(tmp_path):
    (tmp_path / "engine.py").write_text(ENGINE, encoding="utf-8")
    (tmp_path / "in.sav").write_text("partita ")
    instance = DecisionGame("unused.jar", folder=tmp_path)
    instance._command = [sys.executable, "engine.py"]  # percorso relativo: prova anche la cartella di lavoro
    yield instance
    instance.close()


def test_single_turn_writes_the_result_and_leaves_the_source(game, tmp_path) -> None:
    decisions, outcome = game.play_turn(tmp_path / "in.sav", tmp_path / "out.sav", "Holy Roman Empire", ["tech", "unit"], lambda _: 1)
    assert outcome["next"] == "India" and decisions[0]["action"] == 1
    assert (tmp_path / "out.sav").read_text() == "partita act 1tech,unit"
    assert (tmp_path / "in.sav").read_text() == "partita "


def test_someone_elses_turn_is_refused(game, tmp_path) -> None:
    with pytest.raises(EngineError):
        game.play_turn(tmp_path / "in.sav", tmp_path / "out.sav", "India", ["tech"], lambda _: 0)
    assert not (tmp_path / "out.sav").exists()


def test_paths_with_spaces_are_refused(game, tmp_path) -> None:
    with pytest.raises(ValueError):
        game.play_turn(tmp_path / "in con spazi.sav", tmp_path / "out.sav", "India", ["tech"], lambda _: 0)
