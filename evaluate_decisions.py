"""Partite di valutazione: python evaluate_decisions.py [--model file.pt] [--types tech,freetech,policy] --games 80"""

import argparse
import json
from pathlib import Path

import torch
import yaml

from src.agents.decision_policy import DECISION_TYPES, DecisionPolicy
from src.utils.game_pool import run_games

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valutazione sulle mappe mai viste")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--model", help="senza modello gioca l'AI integrata (riferimento)")
    parser.add_argument("--types", default=",".join(DECISION_TYPES))
    parser.add_argument("--games", type=int, default=80)
    parser.add_argument("--label", help="nome del file dei risultati")
    parser.add_argument("--opponents", help="avversari separati da virgola, a rotazione sulle mappe (predefinito: config)")
    parser.add_argument("--difficulty", help="difficoltà (predefinita: config)")
    parser.add_argument("--resume", action="store_true", help="riprende una valutazione interrotta con la stessa etichetta")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg = config["decision"]
    torch.set_num_threads(1)
    policy = DecisionPolicy.load(Path(args.model)) if args.model else None
    label = args.label or (Path(args.model).stem if args.model else "maestro")

    opponents = args.opponents.split(",") if args.opponents else [cfg["opponent"]]
    difficulty = args.difficulty or cfg["difficulty"]

    def task(game, seed: int) -> dict:
        opponent = opponents[seed % len(opponents)]
        if policy is None:
            _, result = game.play(difficulty, seed, opponent, cfg["max_turns"])
        else:
            _, result = game.play(difficulty, seed, opponent, cfg["max_turns"],
                                  args.types.split(","), policy.choose)
        return {**result, "opponent": opponent, "difficulty": difficulty}

    first = cfg["eval_seeds_start"]
    out = Path(cfg["data_dir"]) / f"eval_{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.resume and out.exists():
        results = {int(seed): r for seed, r in json.loads(out.read_text(encoding="utf-8")).items()}
    seeds = [seed for seed in range(first, first + args.games) if seed not in results]
    for seed, result in run_games(config, seeds, task, cfg["workers"]):
        results[seed] = result
        temporary = out.with_suffix(".tmp")  # salvataggio a ogni partita: un'interruzione non perde nulla
        temporary.write_text(json.dumps(results), encoding="utf-8")
        temporary.replace(out)
    wins = sum(r["won"] for r in results.values())
    draws = sum(not r["winner"] for r in results.values())
    print(f"{label}: {wins} vinte, {len(results) - wins - draws} perse, {draws} senza vincitore; salvato in {out}")
