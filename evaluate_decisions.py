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
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg = config["decision"]
    torch.set_num_threads(1)
    policy = DecisionPolicy.load(Path(args.model)) if args.model else None
    label = args.label or (Path(args.model).stem if args.model else "maestro")

    def task(game, seed: int) -> dict:
        if policy is None:
            _, result = game.play(cfg["difficulty"], seed, cfg["opponent"], cfg["max_turns"])
        else:
            _, result = game.play(cfg["difficulty"], seed, cfg["opponent"], cfg["max_turns"],
                                  args.types.split(","), policy.choose)
        return result

    first = cfg["eval_seeds_start"]
    results = dict(run_games(config, range(first, first + args.games), task, cfg["workers"]))
    out = Path(cfg["data_dir"]) / f"eval_{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results), encoding="utf-8")
    wins = sum(r["won"] for r in results.values())
    draws = sum(not r["winner"] for r in results.values())
    print(f"{label}: {wins} vinte, {len(results) - wins - draws} perse, {draws} senza vincitore; salvato in {out}")
