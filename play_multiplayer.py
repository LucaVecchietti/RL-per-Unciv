"""
L'agente gioca un turno dell'utente.

Su una copia:            python play_multiplayer.py partita.sav [--out risultato.sav]
Nella partita online:    python play_multiplayer.py --online "nome della partita" [--send]
Senza --send il turno viene giocato e controllato, ma non inviato.
Con --moves-only fa solo le mosse e lascia aperto il turno: è così che lo usa il pulsante "Gioca l'agente" nel gioco.
"""

import argparse
import shutil
import time
from collections import Counter
from pathlib import Path

import torch
import yaml

from src.agents.decision_policy import ENCODERS, DecisionAgent
from src.envs.decision_game import DecisionGame
from src.utils.unciv_server import Turn, UncivServer, decode_game, read_user_id


class UnsafeTurn(RuntimeError):
    """Qualcosa non torna: il turno non va inviato."""


def play_copy(config: dict, source: Path, target: Path, nation: str, end_turn: bool = True) -> tuple[Counter, dict]:
    """
    Gioca un turno di `nation` partendo da `source` (solo le mosse senza `end_turn`); scrive la partita risultante in `target` e l'anteprima in `target`.preview.

    Lavora su copie di partita e mod dentro `multiplayer.work_dir`: i file dell'utente vengono solo letti.
    Restituisce (quante volte ogni scelta è stata fatta, esito del motore).
    """
    cfg = config["multiplayer"]
    work = Path(cfg["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    if (Path(cfg["unciv_dir"]) / "mods").is_dir():
        shutil.copytree(Path(cfg["unciv_dir"]) / "mods", work / "mods", dirs_exist_ok=True)
    copy, result = work / "turno_da_giocare.sav", work / "turno_giocato.sav"
    preview = Path(f"{result}.preview")
    shutil.copyfile(source, copy)
    for old in (result, preview):
        old.unlink(missing_ok=True)
    folder = Path(config["decision"]["save_dir"])
    agent = DecisionAgent.load(str(path) for domain in ENCODERS if (path := folder / f"{cfg['agent']}_{domain}.pt").exists())
    moves: Counter = Counter()

    def choose(decision: dict) -> int:
        index = agent.choose(decision)
        moves[decision["type"], decision["options"][index][0]] += 1
        return index

    game = DecisionGame.from_config({**config, "decision": {**config["decision"], "jar_path": cfg["jar_path"]}}, work)
    try:
        # "teach": per le unità il motore indica anche cosa farebbe l'automazione, che decide sulle azioni sconosciute alle reti
        _, outcome = game.play_turn(copy, result, nation, [*agent.types, "teach"], choose, keep=lambda _: None, end_turn=end_turn)
    finally:
        game.close()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(result, target)
    shutil.copyfile(preview, f"{target}.preview")
    return moves, outcome


def check_result(before: Turn, after: Turn, preview: Turn, nation: str) -> None:
    """Il risultato è la stessa partita, un passo avanti, con il turno a qualcun altro? Altrimenti solleva UnsafeTurn."""
    if after.game_id != before.game_id or preview.game_id != before.game_id:
        raise UnsafeTurn("il risultato non è la stessa partita")
    if after.number not in (before.number, before.number + 1):
        raise UnsafeTurn(f"il turno è passato da {before.number} a {after.number}")
    if after.nation == nation:
        raise UnsafeTurn("il turno risulta ancora nostro")
    if (preview.number, preview.nation) != (after.number, after.nation):
        raise UnsafeTurn("l'anteprima non corrisponde alla partita")


def play_online(config: dict, server: UncivServer, game_id: str, user_id: str, send: bool) -> tuple[str, Counter]:
    """
    Gioca il turno dell'utente nella partita online, se tocca a lui, e lo invia solo con `send`.

    Prima di inviare conserva la partita com'era e controlla che sul server non sia cambiata nel frattempo.
    Restituisce (che cosa è successo, mosse).
    """
    cfg = config["multiplayer"]
    original = server.download(game_id)
    before = Turn.of(original)
    if before.player_id != user_id or before.nation != cfg["nation"]:
        return f"turno {before.number}: tocca a {before.nation}, niente da fare", Counter()
    folder = Path(cfg["work_dir"]) / "online"
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"turno_{before.number}_{time.strftime('%Y%m%d_%H%M%S')}"
    backup, played = Path(f"{stem}_prima.sav"), Path(f"{stem}_dopo.sav")
    backup.write_text(original, encoding="utf-8", newline="")
    moves, _ = play_copy(config, backup, played, before.nation)
    result, preview = played.read_text(encoding="utf-8"), Path(f"{played}.preview").read_text(encoding="utf-8")
    after = Turn.of(result)
    check_result(before, after, Turn.of(preview), before.nation)
    if not send:
        return f"turno {before.number} giocato ma NON inviato: {played}", moves
    if server.download(game_id) != original:
        raise UnsafeTurn("la partita sul server è cambiata mentre l'agente giocava")
    server.upload(game_id, result, preview)
    if server.download(game_id) != result:
        raise UnsafeTurn(f"dopo l'invio il server ha una partita diversa; quella di prima è in {backup}")
    return f"turno {before.number} INVIATO; ora tocca a {after.nation}", moves


def show(moves: Counter) -> None:
    """Riassunto delle mosse, senza le scelte che non fanno nulla."""
    for (kind, name), times in sorted(moves.items(), key=lambda item: (item[0][0], -item[1])):
        if name not in ("Nothing", "Skip", "Stay", "NoFocus"):
            print(f"  {kind}: {name} x{times}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Un turno dell'agente al posto dell'utente")
    parser.add_argument("game", type=Path, nargs="?", help="partita salvata; viene solo letta")
    parser.add_argument("--out", type=Path, help="dove scrivere il risultato (predefinito: multiplayer.work_dir/risultato.sav)")
    parser.add_argument("--online", metavar="NOME", help="nome della partita nell'elenco multiplayer del gioco")
    parser.add_argument("--send", action="store_true", help="invia il turno al server (solo partite in multiplayer.allowed)")
    parser.add_argument("--moves-only", action="store_true", help="fa le mosse senza chiudere il turno")
    parser.add_argument("--nation", help="civiltà da giocare (predefinita: config)")
    parser.add_argument("--config", default="config/default_config.yaml")
    args = parser.parse_args()
    if bool(args.game) == bool(args.online):
        raise SystemExit("indicare una partita salvata oppure --online")
    if args.online and args.moves_only:
        raise SystemExit("--moves-only vale solo per una partita salvata")
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg = config["multiplayer"]
    cfg["nation"] = args.nation or cfg["nation"]
    torch.set_num_threads(1)
    if args.online:
        if args.send and args.online not in cfg["allowed"]:
            raise SystemExit("invio non autorizzato per questa partita (multiplayer.allowed)")
        home = Path(cfg["unciv_dir"])
        user_id = read_user_id(home / "GameSettings.json")
        game_id = decode_game((home / "MultiplayerGames" / args.online).read_text(encoding="utf-8"))["gameId"]
        message, moves = play_online(config, UncivServer(cfg["server"], user_id, cfg["timeout"]), game_id, user_id, args.send)
        print(message)
    else:
        out = args.out or Path(cfg["work_dir"]) / "risultato.sav"
        if out.resolve() == args.game.resolve():
            raise SystemExit("--out non può essere la partita di partenza")
        moves, outcome = play_copy(config, args.game, out, cfg["nation"], not args.moves_only)
        print(f"Turno {outcome['turn']} giocato; ora tocca a {outcome['next']} (turno {outcome['next_turn']}). Salvato in {out}")
    show(moves)
