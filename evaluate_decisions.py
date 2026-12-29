"""Partite di valutazione: python evaluate_decisions.py [--model civ.pt,city.pt] --games 80"""

import argparse
import json
from pathlib import Path
from typing import Callable

import torch
import yaml

from src.agents.decision_policy import DecisionAgent
from src.utils.files import write_atomic
from src.envs.decision_game import DecisionGame
from src.utils.game_pool import run_games_apart
from src.utils.live_view import make_live_view
from src.utils.scenarios import make_scenario, varied_settings


def evaluation_player(config: dict, payload: dict) -> Callable[[DecisionGame, int], dict]:
    """
    Compito di un processo delle partite di valutazione.

    Args:
        payload: "models" (file delle reti, vuoto = AI integrata), "opponents", "difficulty", "varied", "watch" (secondi per turno o None).
    """
    torch.set_num_threads(1)
    cfg = config["decision"]
    policy = DecisionAgent.load(payload["models"]) if payload["models"] else None
    opponents, difficulty, watch = payload["opponents"], payload["difficulty"], payload["watch"]

    def task(game: DecisionGame, seed: int) -> dict:
        scenario = make_scenario(varied_settings(cfg), seed) if payload["varied"] else None
        opponent = ", ".join(scenario.opponents) if scenario else opponents[seed % len(opponents)]
        role = "watch" if watch else "agent" if policy else "teacher"
        live = {"live": make_live_view(config, game.slot, role, watch),
                "live_turns": 1 if watch else cfg["live"]["turns"], "scenario": scenario, "keep": lambda _: None}
        if policy is None:
            _, result = game.play(difficulty, seed, opponent, cfg["max_turns"], **live)
        else:
            _, result = game.play(difficulty, seed, opponent, cfg["max_turns"],
                                  policy.types, policy.choose, **live)
        setting = {"nation": scenario.nation, "map_type": scenario.map_type, "map_size": scenario.map_size, "speed": scenario.speed, "mod": scenario.mod} if scenario else {}
        return {**result, "opponent": opponent, "difficulty": difficulty, **setting}

    return task


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valutazione sulle mappe mai viste")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--model", help="una o più reti separate da virgola; senza, gioca l'AI integrata (riferimento)")
    parser.add_argument("--games", type=int, default=80)
    parser.add_argument("--label", help="nome del file dei risultati")
    parser.add_argument("--opponents", help="avversari separati da virgola, a rotazione sulle mappe (predefinito: config)")
    parser.add_argument("--varied", action="store_true", help="civiltà, avversari e mappe varie (decision.scenarios) invece del duello fisso")
    parser.add_argument("--difficulty", help="difficoltà (predefinita: config)")
    parser.add_argument("--watch", type=float, metavar="SECONDI",
                        help="una partita alla volta, un turno ogni SECONDI, da guardare nella dashboard")
    parser.add_argument("--resume", action="store_true", help="riprende una valutazione interrotta con la stessa etichetta")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg = config["decision"]
    label = args.label or ("guardata" if args.watch else None) or ("+".join(Path(m).stem for m in args.model.split(",")) if args.model else "maestro")

    payload = {"models": args.model.split(",") if args.model else [], "varied": args.varied, "watch": args.watch,
               "opponents": args.opponents.split(",") if args.opponents else [cfg["opponent"]], "difficulty": args.difficulty or cfg["difficulty"]}

    first = cfg["eval_seeds_start"]
    out = Path(cfg["data_dir"]) / f"eval_{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.resume and out.exists():
        results = {int(seed): r for seed, r in json.loads(out.read_text(encoding="utf-8")).items()}
    seeds = [seed for seed in range(first, first + args.games) if seed not in results]
    for seed, result in run_games_apart(config, seeds, evaluation_player, payload, 1 if args.watch else cfg["workers"]):
        results[seed] = result
        write_atomic(out, json.dumps(results))  # a ogni partita: un'interruzione non perde nulla
    wins = sum(r["won"] for r in results.values())
    draws = sum(not r["winner"] for r in results.values())
    print(f"{label}: {wins} vinte, {len(results) - wins - draws} perse, {draws} senza vincitore; salvato in {out}")
