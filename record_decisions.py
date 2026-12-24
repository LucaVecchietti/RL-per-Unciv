"""Registra le decisioni dell'AI integrata: python record_decisions.py --games 600"""

import argparse
import gzip
import json
import time
from pathlib import Path

import yaml

from src.utils.game_pool import run_games

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Registrazione delle decisioni del maestro")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--games", type=int, default=600)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg = config["decision"]
    folder = Path(cfg["data_dir"]) / "teacher"
    folder.mkdir(parents=True, exist_ok=True)
    start_seed = cfg["record_seeds_start"]
    seeds = [s for s in range(start_seed, start_seed + args.games) if not (folder / f"{s}.json.gz").exists()]
    print(f"{args.games - len(seeds)} già registrate, {len(seeds)} da giocare", flush=True)

    def task(game, seed: int) -> dict:
        decisions, result = game.play(cfg["difficulty"], seed, cfg["opponent"], cfg["max_turns"])
        return {"seed": seed, "decisions": decisions, "result": result}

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
