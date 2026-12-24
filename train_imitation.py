"""Imitazione dell'AI integrata: python train_imitation.py"""

import argparse
import copy
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from src.agents.decision_policy import DecisionEncoder, DecisionPolicy, collate
from src.envs.decision_game import DecisionGame


def load_games(folder: Path) -> list[dict]:
    """Legge le partite registrate, in ordine di seed."""
    games = []
    for path in sorted(folder.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            games.append(json.load(f))
    return games


def prepare(games: list[dict], encoder: DecisionEncoder) -> list[tuple]:
    """Righe (decisione codificata, scelta del maestro, vittoria, tipo); scarta le scelte obbligate."""
    return [(encoder.encode(d), d["teacher"], float(g["result"]["won"]), d["type"])
            for g in games for d in g["decisions"] if len(d["options"]) > 1]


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
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg, hyper = config["decision"], config["decision"]["imitation"]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    game = DecisionGame.from_config(config)
    try:
        encoder = DecisionEncoder(game.vocabulary())
    finally:
        game.close()
    games = load_games(Path(cfg["data_dir"]) / "teacher")
    held_out = max(1, int(len(games) * hyper["validation_fraction"]))
    train, valid = prepare(games[held_out:], encoder), prepare(games[:held_out], encoder)
    print(f"{len(games)} partite, {len(train)} decisioni di training, {len(valid)} di verifica", flush=True)

    policy = DecisionPolicy(encoder, **cfg["net"])
    optimizer = torch.optim.AdamW(policy.parameters(), lr=hyper["learning_rate"], weight_decay=hyper["weight_decay"])
    best, best_weights, stale = float("inf"), None, 0
    for epoch in range(1, hyper["epochs"] + 1):
        policy.train()
        order = rng.permutation(len(train))
        for i in range(0, len(order), hyper["batch_size"]):
            part = [train[j] for j in order[i:i + hyper["batch_size"]]]
            logits, value = policy(*collate([r[0] for r in part]))
            loss = (F.cross_entropy(logits, torch.tensor([r[1] for r in part]))
                    + hyper["value_weight"] * F.binary_cross_entropy_with_logits(value, torch.tensor([r[2] for r in part])))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        report = evaluate(policy, valid, hyper["batch_size"])
        print(epoch, round(report["loss"], 4), "accordo (modello, caso):", report["agree"], flush=True)
        if report["loss"] < best:
            best, best_weights, stale = report["loss"], copy.deepcopy(policy.state_dict()), 0
        else:
            stale += 1
            if stale >= hyper["patience"]:
                break
    policy.load_state_dict(best_weights)
    target = Path(cfg["save_dir"]) / "imitation.pt"
    policy.save(target)
    print("salvato in", target)
