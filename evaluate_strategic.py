"""
Valutazione su mappe fisse, mai viste in training.

  python evaluate_strategic.py --strategy Neutra --games 40     # baseline: AI integrata
  python evaluate_strategic.py --model models/checkpoints/strategic/strategic_final.zip --games 40
  python evaluate_strategic.py --strategy Neutra --watch 0.7    # un turno alla volta, da guardare nella dashboard
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import yaml

from dashboard import summarize
from src.envs.strategic_env import StrategicEnv


def play(config_path: str, worker: int, seeds: list[int], role: str,
         model_path: Optional[str], strategy: Optional[str], watch: Optional[float] = None) -> list[dict]:
    """Gioca una partita per seed con un modello oppure con una strategia fissa."""
    model = None
    if model_path:
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
    env = StrategicEnv(config_path, env_rank=worker, role=role, watch_delay=watch)
    results = []
    try:
        for seed in seeds:
            try:
                obs, _ = env.reset(options={"map_seed": seed})
            except RuntimeError as error:
                print(f"mappa {seed} saltata: {error}", flush=True)
                continue
            done = False
            while not done:
                action = model.predict(obs, deterministic=True)[0] if model else env.strategy_names.index(strategy)
                obs, _, done, _, info = env.step(int(action))
            results.append({"map_seed": seed, "outcome": info["outcome"], "share": info["score_share"],
                            "turn": info["turn"]})
    finally:
        env.close()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valutazione strategica")
    parser.add_argument("--config", default="config/default_config.yaml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model")
    group.add_argument("--strategy")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--watch", type=float, default=None, metavar="SECONDI",
                        help="gioca una partita alla volta, un turno ogni SECONDI; non salva risultati")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["strategic"]
    if args.strategy and args.strategy not in cfg["strategies"]:
        parser.error(f"strategia sconosciuta: {args.strategy} (disponibili: {', '.join(cfg['strategies'])})")
    label = "eval" if args.model else "baseline" if args.strategy == next(iter(cfg["strategies"])) else args.strategy
    all_seeds = [cfg["eval_seeds_start"] + i for i in range(args.games)]
    if args.watch is not None:
        play(args.config, 0, all_seeds, "watch", args.model, args.strategy, args.watch)
        raise SystemExit
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(play, args.config, w, all_seeds[w::args.workers], label, args.model, args.strategy)
                   for w in range(args.workers)]
        rows = sorted((r for f in futures for r in f.result()), key=lambda r: r["map_seed"])
    out = Path(cfg["log_dir"]) / f"valutazione_{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(label, summarize(rows), "salvato in", out)
