"""Un turno su una copia della partita, con un motore finto."""

import base64
import gzip
import json
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import play_multiplayer
from src.envs.decision_game import DecisionGame, EngineError
from src.utils.unciv_server import ServerError, UncivServer

ENGINE = '''import sys, pathlib
print("READY", flush=True)
_, source, target, nation, types, *moves = sys.stdin.readline().split()
if nation != "Holy_Roman_Empire":
    print("error IllegalStateException: non è il turno", flush=True)
    sys.exit()
print('Q {"type": "tech", "options": [["Pottery", 1], ["Mining", 2]], "teacher": 0}', flush=True)
answer = sys.stdin.readline().strip()
pathlib.Path(target).write_text(pathlib.Path(source).read_text() + answer + types + "".join(moves))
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


def test_turn_can_be_left_open(game, tmp_path) -> None:
    game.play_turn(tmp_path / "in.sav", tmp_path / "out.sav", "Holy Roman Empire", ["tech"], lambda _: 0, end_turn=False)
    assert (tmp_path / "out.sav").read_text() == "partita act 0techmoves"


def test_someone_elses_turn_is_refused(game, tmp_path) -> None:
    with pytest.raises(EngineError):
        game.play_turn(tmp_path / "in.sav", tmp_path / "out.sav", "India", ["tech"], lambda _: 0)
    assert not (tmp_path / "out.sav").exists()


def test_paths_with_spaces_are_refused(game, tmp_path) -> None:
    with pytest.raises(ValueError):
        game.play_turn(tmp_path / "in con spazi.sav", tmp_path / "out.sav", "India", ["tech"], lambda _: 0)


# --- partita online, con un server finto in memoria e un turno finto ---

def saved(turn: int, nation: str, game_id: str = "partita-1") -> str:
    """Partita minima, compressa come sul server."""
    game = {"gameId": game_id, "turns": turn, "currentPlayer": nation,
            "civilizations": [{"civName": "India", "playerId": "io"}, {"civName": "Egypt", "playerId": "altro"}]}
    return base64.b64encode(gzip.compress(json.dumps(game).encode())).decode()


class FakeServer:
    """Server in memoria che ricorda l'ordine delle scritture."""

    def __init__(self, game: str) -> None:
        self.game, self.sent = game, []

    def download(self, game_id: str) -> str:
        return self.game

    def upload(self, game_id: str, game: str, preview: str) -> None:
        self.game = game
        self.sent.append(preview)


@pytest.fixture
def online(tmp_path, monkeypatch):
    """Funzione che gioca online con un risultato prestabilito; `during` accade mentre l'agente gioca."""
    config = {"multiplayer": {"work_dir": str(tmp_path), "nation": "India"}}

    def run(server: FakeServer, result: str, send: bool = True, during=lambda: None):
        def fake_turn(_config, _source, target, _nation):
            target.write_text(result)
            Path(f"{target}.preview").write_text(result)
            during()
            return Counter({("tech", "Mining"): 1}), {}
        monkeypatch.setattr(play_multiplayer, "play_copy", fake_turn)
        return play_multiplayer.play_online(config, server, "partita-1", "io", send)
    return run


def test_turn_is_sent_after_a_backup(online, tmp_path) -> None:
    server, before, after = FakeServer(saved(5, "India")), saved(5, "India"), saved(6, "Egypt")
    message, moves = online(server, after)
    assert server.game == after and len(server.sent) == 1 and "INVIATO" in message and moves
    assert next((tmp_path / "online").glob("*_prima.sav")).read_text() == before


def test_nothing_is_sent_without_send_or_when_it_is_not_our_turn(online) -> None:
    server = FakeServer(saved(5, "India"))
    assert "NON inviato" in online(server, saved(6, "Egypt"), send=False)[0] and not server.sent
    server = FakeServer(saved(5, "Egypt"))
    assert "niente da fare" in online(server, saved(6, "Egypt"))[0] and not server.sent


@pytest.mark.parametrize("result", [saved(6, "Egypt", "altra-partita"), saved(9, "Egypt"), saved(5, "India")])
def test_suspicious_results_are_never_sent(online, result) -> None:
    server = FakeServer(saved(5, "India"))
    with pytest.raises(play_multiplayer.UnsafeTurn):
        online(server, result)
    assert not server.sent


def test_game_changed_on_the_server_meanwhile_is_not_overwritten(online) -> None:
    server = FakeServer(saved(5, "India"))
    with pytest.raises(play_multiplayer.UnsafeTurn):
        online(server, saved(6, "Egypt"), during=lambda: setattr(server, "game", saved(6, "Egypt") + "\n"))
    assert not server.sent


def test_server_speaks_http_and_hides_the_game_id() -> None:
    files, order = {"partita-1": "contenuto"}, []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            name = self.path.removeprefix("/files/")
            self.send_response(200 if name in files else 404)
            self.end_headers()
            self.wfile.write(files.get(name, "").encode())

        def do_PUT(self) -> None:
            name = self.path.removeprefix("/files/")
            order.append((name, self.headers["Authorization"]))
            files[name] = self.rfile.read(int(self.headers["Content-Length"])).decode()
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_: object) -> None:
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        server = UncivServer(f"http://127.0.0.1:{http.server_port}", "io", timeout=5)
        assert server.download("partita-1") == "contenuto"
        server.upload("partita-1", "nuova", "anteprima")
        assert [name for name, _ in order] == ["partita-1", "partita-1_Preview"] and files["partita-1"] == "nuova"
        assert order[0][1] == "Basic " + base64.b64encode(b"io:").decode()
        with pytest.raises(ServerError) as error:
            server.download("segreta")
        assert "segreta" not in str(error.value)
    finally:
        http.shutdown()
        http.server_close()
