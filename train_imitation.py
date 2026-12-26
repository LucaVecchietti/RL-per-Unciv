"""Imitazione dell'AI integrata: python train_imitation.py --domain city"""

import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from src.agents.decision_policy import ENCODERS, CivEncoder, DecisionPolicy, collate
from src.envs.decision_game import DecisionGame


def load_games(folder: Path) -> Iterator[dict]:
    """Legge le partite registrate una alla volta, in ordine di seed (tutte insieme riempirebbero la RAM)."""
    for path in sorted(folder.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            yield json.load(f)


def prepare(games: Iterable[dict], encoder: CivEncoder, limit: Optional[int] = None) -> list[list[tuple]]:
    """
    Per ogni partita, righe (decisione codificata, scelta del maestro, vittoria, tipo); scarta le scelte obbligate.

    `limit`: decisioni tenute per partita, estratte in modo uniforme (con tutte, le unità non starebbero in RAM).
    """
    result = []
    for game in games:
        won = float(game["result"]["won"])
        rows = []
        decisions = [d for d in game["decisions"] if len(d["options"]) > 1]
        if limit and len(decisions) > limit:
            decisions = random.Random(game["seed"]).sample(decisions, limit)
        for d in decisions:
            state, ids, features = encoder.encode(d)
            rows.append(((state.astype(np.float16), ids, features.astype(np.float16)), d["teacher"], won, d["type"]))
        result.append(rows)
    return result


@torch.no_grad()
def evaluate(policy: DecisionPolicy, rows: list[tuple], batch: int) -> dict:
    """Perdita di imitazione e accordo col maestro per tipo, confrontato con la scelta a caso."""
    policy.eval()
    loss, hits, chance = 0.0, defaultdict(list), defaultdict(list)
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        logits, _ = policy(*collate([r[0] for r in part]))
        target = torch.tensor([r[1] for r in part])
        loss += F.cross_entropy(logits, target, reduction="sum").item()
        for row, right in zip(part, (logits.argmax(1) == target).tolist()):
            hits[row[3]].append(right)
            chance[row[3]].append(1 / len(row[0][1]))
    return {"loss": loss / len(rows),
            "agree": {k: (round(float(np.mean(v)), 3), round(float(np.mean(chance[k])), 3)) for k, v in hits.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Imitazione del maestro")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--domain", choices=list(ENCODERS), default="civ")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg, hyper = config["decision"], config["decision"]["imitation"]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    game = DecisionGame.from_config(config)
    try:
        encoder = ENCODERS[args.domain](game.vocabulary())
    finally:
        game.close()
    games = prepare(load_games(Path(cfg["data_dir"]) / f"teacher_{args.domain}"), encoder,
                    hyper["max_decisions"].get(args.domain))
    step = round(1 / hyper["validation_fraction"])  # una partita ogni `step`: la verifica comprende tutti i giri di registrazione
    train, valid = [r for i, g in enumerate(games) if i % step for r in g], [r for g in games[::step] for r in g]
    counts = Counter(r[3] for r in train)
    # i tipi rari contano di più, senza arrivare alla parità: con pochi esempi sarebbe solo rumore
    weight = {kind: (len(train) / (len(counts) * n)) ** 0.5 for kind, n in counts.items()}
    print(f"{len(games)} partite, {len(train)} decisioni di training, {len(valid)} di verifica", flush=True)

    policy = DecisionPolicy(encoder, **cfg["net"])
    optimizer = torch.optim.AdamW(policy.parameters(), lr=hyper["learning_rate"], weight_decay=hyper["weight_decay"])
    best, stale = float("inf"), 0
    target = Path(cfg["save_dir"]) / f"imitation_{args.domain}.pt"
    for epoch in range(1, hyper["epochs"] + 1):
        policy.train()
        order = rng.permutation(len(train))
        for i in range(0, len(order), hyper["batch_size"]):
            part = [train[j] for j in order[i:i + hyper["batch_size"]]]
            logits, value = policy(*collate([r[0] for r in part]))
            imitation = F.cross_entropy(logits, torch.tensor([r[1] for r in part]), reduction="none")
            loss = ((imitation * torch.tensor([weight[r[3]] for r in part])).mean()
                    + hyper["value_weight"] * F.binary_cross_entropy_with_logits(value, torch.tensor([r[2] for r in part])))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        report = evaluate(policy, valid, hyper["batch_size"])
        print(epoch, round(report["loss"], 4), "accordo (modello, caso):", report["agree"], flush=True)
        if report["loss"] < best:
            best, stale = report["loss"], 0
            policy.save(target)  # un'interruzione non butta via il lavoro fatto
        else:
            stale += 1
            if stale >= hyper["patience"]:
                break
    print("salvato in", target)
