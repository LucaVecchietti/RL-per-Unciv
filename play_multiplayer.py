"""Gioca un turno dell'utente su una COPIA di una partita: python play_multiplayer.py partita.sav [--out risultato.sav]"""

import argparse
import shutil
from collections import Counter
from pathlib import Path

import torch
import yaml

from src.agents.decision_policy import ENCODERS, DecisionAgent
from src.envs.decision_game import DecisionGame


def play_copy(config: dict, source: Path, target: Path, nation: str) -> tuple[Counter, dict]:
    """
    Gioca un turno di `nation` partendo da `source` e scrive la partita risultante in `target`.

    Lavora su copie di partita e mod dentro `multiplayer.work_dir`: i file dell'utente vengono solo letti.
    Restituisce (quante volte ogni scelta è stata fatta, esito del motore).
    """
    cfg = config["multiplayer"]
    work = Path(cfg["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    if Path(cfg["mods_dir"]).is_dir():
        shutil.copytree(cfg["mods_dir"], work / "mods", dirs_exist_ok=True)
    copy, result = work / "turno_da_giocare.sav", work / "turno_giocato.sav"
    shutil.copyfile(source, copy)
    result.unlink(missing_ok=True)
    folder = Path(config["decision"]["save_dir"])
    agent = DecisionAgent.load(str(path) for domain in ENCODERS if (path := folder / f"{cfg['agent']}_{domain}.pt").exists())
    moves: Counter = Counter()

    def choose(decision: dict) -> int:
        index = agent.choose(decision)
        moves[decision["type"], decision["options"][index][0]] += 1
        return index

    game = DecisionGame.from_config(config, work)
    try:
        # "teach": per le unità il motore indica anche cosa farebbe l'automazione, che decide sulle azioni sconosciute alle reti
        _, outcome = game.play_turn(copy, result, nation, [*agent.types, "teach"], choose, keep=lambda _: None)
    finally:
        game.close()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(result, target)
    return moves, outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Un turno dell'agente su una copia di una partita")
    parser.add_argument("game", type=Path, help="partita salvata; viene solo letta")
    parser.add_argument("--out", type=Path, help="dove scrivere il risultato (predefinito: multiplayer.work_dir/risultato.sav)")
    parser.add_argument("--nation", help="civiltà da giocare (predefinita: config)")
    parser.add_argument("--config", default="config/default_config.yaml")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    torch.set_num_threads(1)
    out = args.out or Path(config["multiplayer"]["work_dir"]) / "risultato.sav"
    if out.resolve() == args.game.resolve():
        raise SystemExit("--out non può essere la partita di partenza")
    moves, outcome = play_copy(config, args.game, out, args.nation or config["multiplayer"]["nation"])
    print(f"Turno {outcome['turn']} giocato; ora tocca a {outcome['next']} (turno {outcome['next_turn']}). Salvato in {out}")
    for (kind, name), times in sorted(moves.items(), key=lambda item: (item[0][0], -item[1])):
        if name not in ("Nothing", "Skip", "Stay", "NoFocus"):
            print(f"  {kind}: {name} x{times}")
