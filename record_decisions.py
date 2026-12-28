"""Registra le decisioni dell'AI integrata: python record_decisions.py --domain city --games 600"""

import argparse
import gzip
import json
import random
import time
from pathlib import Path

import torch
import yaml

from src.agents.decision_policy import ENCODERS, DecisionAgent
from src.utils.game_pool import run_games
from src.utils.live_view import make_live_view
from src.utils.scenarios import make_scenario, varied_settings

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Registrazione delle decisioni del maestro")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--domain", default="civ", help=f"ambiti registrati nelle stesse partite, separati da virgola ({', '.join(ENCODERS)})")
    parser.add_argument("--agent", default="", help="reti già addestrate (separate da virgola) che giocano gli altri ambiti")
    parser.add_argument("--student", default="", help="reti degli ambiti registrati che giocano una parte delle mosse (quota casuale per partita); "
                        "il maestro indica comunque la scelta giusta, così la rete impara anche dalle situazioni in cui si mette da sola")
    parser.add_argument("--round", type=int, default=0, help="giro di registrazione: ogni giro usa mappe proprie e si aggiunge ai precedenti")
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--varied", action="store_true", help="civiltà, avversari e mappe varie (decision.scenarios) invece del duello fisso")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg = config["decision"]
    torch.set_num_threads(1)
    domains = args.domain.split(",")
    if not set(domains) <= set(ENCODERS):
        raise SystemExit(f"ambiti sconosciuti: {args.domain}")
    recorded = [kind for d in domains for kind in ENCODERS[d].types]
    requested = [kind for d in domains for kind in ENCODERS[d].recorded or ENCODERS[d].types]
    agent = DecisionAgent.load(p for p in args.agent.split(",") if p)
    if set(agent.types) & set(recorded):
        raise SystemExit("l'ambito registrato deve restare al maestro")
    student = DecisionAgent.load(p for p in args.student.split(",") if p)
    if not set(student.types) <= set(recorded):
        raise SystemExit("--student accetta solo reti degli ambiti registrati")
    folders = {d: Path(cfg["data_dir"]) / f"teacher_{d}" for d in domains}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    start_seed = cfg["record_seeds_start"] + args.round * cfg["record_round_seeds"]
    seeds = [s for s in range(start_seed, start_seed + args.games) if not all((f / f"{s}.json.gz").exists() for f in folders.values())]
    print(f"{args.games - len(seeds)} partite registrate in precedenza, {len(seeds)} da giocare", flush=True)

    def task(game, seed: int) -> dict:
        rng = random.Random(seed)
        share = rng.random()

        def choose(decision: dict) -> int:
            if decision["type"] not in recorded:
                return agent.choose(decision)
            if decision["type"] in student.types and rng.random() < share:
                return student.choose(decision)
            return max(decision["teacher"], 0)  # -1: il maestro farebbe qualcosa che non è tra le opzioni

        decisions, result = game.play(cfg["difficulty"], seed, cfg["opponent"], cfg["max_turns"],
                                      [*requested, *agent.types], choose,
                                      make_live_view(config, game.slot, "record"), cfg["live"]["turns"],
                                      scenario=make_scenario(varied_settings(cfg), seed) if args.varied else None)
        kept = {}
        for d in domains:
            kept[d] = [x for x in decisions if x["type"] in ENCODERS[d].types and x["teacher"] >= 0]
            limit = cfg["record_limits"].get(d)
            if limit and len(kept[d]) > limit:  # campione uniforme: non altera le proporzioni tra le scelte del maestro
                kept[d] = [kept[d][i] for i in sorted(random.Random(seed).sample(range(len(kept[d])), limit))]
        return {"decisions": kept, "result": result}

    began, wins = time.time(), 0
    for n, (seed, data) in enumerate(run_games(config, seeds, task, cfg["workers"]), 1):
        for domain, folder in folders.items():
            target = folder / f"{seed}.json.gz"
            temporary = target.with_suffix(".tmp")
            with gzip.open(temporary, "wt", encoding="utf-8") as f:
                json.dump({"seed": seed, "decisions": data["decisions"][domain], "result": data["result"]}, f)
            temporary.replace(target)
        wins += data["result"]["won"]
        if n % 20 == 0:
            print(f"{n}/{len(seeds)} partite, {wins / n:.0%} vinte, {n / (time.time() - began) * 3600:.0f}/ora", flush=True)
