"""Registra le decisioni dell'AI integrata: python record_decisions.py --domain city --games 600"""

import argparse
import gzip
import json
import time
from pathlib import Path

import torch
import yaml

from src.agents.decision_policy import ENCODERS, DecisionAgent
from src.utils.game_pool import run_games
from src.utils.scenarios import make_scenario

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Registrazione delle decisioni del maestro")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--domain", choices=list(ENCODERS), default="civ")
    parser.add_argument("--agent", default="", help="reti già addestrate (separate da virgola) che giocano gli altri ambiti")
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--varied", action="store_true", help="civiltà, avversari e mappe varie (decision.scenarios) invece del duello fisso")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg = config["decision"]
    torch.set_num_threads(1)
    recorded = ENCODERS[args.domain].types
    agent = DecisionAgent.load(p for p in args.agent.split(",") if p)
    if set(agent.types) & set(recorded):
        raise SystemExit("l'ambito registrato deve restare al maestro")
    folder = Path(cfg["data_dir"]) / f"teacher_{args.domain}"
    folder.mkdir(parents=True, exist_ok=True)
    start_seed = cfg["record_seeds_start"]
    seeds = [s for s in range(start_seed, start_seed + args.games) if not (folder / f"{s}.json.gz").exists()]
    print(f"{args.games - len(seeds)} partite registrate in precedenza, {len(seeds)} da giocare", flush=True)

    def choose(decision: dict) -> int:
        return decision["teacher"] if decision["type"] in recorded else agent.choose(decision)

    def task(game, seed: int) -> dict:
        decisions, result = game.play(cfg["difficulty"], seed, cfg["opponent"], cfg["max_turns"],
                                      [*recorded, *agent.types], choose,
                                      scenario=make_scenario(cfg["scenarios"], seed) if args.varied else None)
        return {"seed": seed, "decisions": [d for d in decisions if d["type"] in recorded], "result": result}

    began, wins = time.time(), 0
    for n, (seed, data) in enumerate(run_games(config, seeds, task, cfg["workers"]), 1):
        target = folder / f"{seed}.json.gz"
        temporary = target.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as f:
            json.dump(data, f)
        temporary.replace(target)
        wins += data["result"]["won"]
        if n % 20 == 0:
            print(f"{n}/{len(seeds)} partite, {wins / n:.0%} vinte, {n / (time.time() - began) * 3600:.0f}/ora", flush=True)
