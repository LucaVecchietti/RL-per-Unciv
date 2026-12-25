"""PPO sulle decisioni, a partire dall'imitazione: python train_decision_rl.py --domain city --agent civ.pt --minutes 60"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from src.agents.decision_policy import ENCODERS, DecisionAgent, DecisionPolicy, collate
from src.utils.game_pool import run_games
from src.utils.live_view import make_live_view


def advantages(values: np.ndarray, outcome: float, lam: float) -> np.ndarray:
    """GAE senza sconto: l'unica ricompensa è l'esito (1 vittoria, 0 altrimenti) dopo l'ultima decisione."""
    following = np.append(values[1:], outcome)
    result, running = np.zeros_like(values), 0.0
    for t in reversed(range(len(values))):
        running = following[t] - values[t] + lam * running
        result[t] = running
    return result


@torch.no_grad()
def predict(policy: DecisionPolicy, inputs: tuple[torch.Tensor, ...], size: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """Come `policy(*inputs)`, ma a blocchi: tutte le decisioni insieme occuperebbero diversi GB."""
    parts = [policy(*(x[i:i + size] for x in inputs)) for i in range(0, len(inputs[0]), size)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


@torch.no_grad()
def build_batch(policy: DecisionPolicy, reference: DecisionPolicy, games: list[tuple[list[dict], dict]],
                lam: float) -> dict[str, torch.Tensor]:
    """Trasforma le partite giocate nei tensori per l'aggiornamento."""
    encoded, actions, gains, targets = [], [], [], []
    for decisions, result in games:
        if not decisions:
            continue
        rows = [policy.encoder.encode(d) for d in decisions]
        values = torch.sigmoid(policy(*collate(rows))[1]).numpy().astype(np.float64)
        gain = advantages(values, float(result["won"]), lam)
        encoded += rows
        actions += [d["action"] for d in decisions]
        gains.append(gain)
        targets.append(np.clip(values + gain, 0.0, 1.0))
    states, ids, features, mask = collate(encoded)
    action = torch.tensor(actions)
    old = F.log_softmax(predict(policy, (states, ids, features, mask))[0], dim=1)
    gain = torch.tensor(np.concatenate(gains), dtype=torch.float32)
    return {"states": states, "ids": ids, "features": features, "mask": mask, "action": action,
            "old": old.gather(1, action[:, None])[:, 0],
            "reference": F.log_softmax(predict(reference, (states, ids, features, mask))[0], dim=1),
            "gain": (gain - gain.mean()) / (gain.std() + 1e-8),
            "target": torch.tensor(np.concatenate(targets), dtype=torch.float32)}


def update(policy: DecisionPolicy, optimizer: torch.optim.Optimizer, batch: dict[str, torch.Tensor],
           hyper: dict) -> dict[str, float]:
    """Alcune epoche di PPO, con penalità per l'allontanamento dal maestro."""
    policy.train()
    kl = torch.zeros(())
    for _ in range(hyper["epochs"]):
        for index in torch.randperm(len(batch["action"])).split(hyper["batch_size"]):
            part = {k: v[index] for k, v in batch.items()}
            logits, value = policy(part["states"], part["ids"], part["features"], part["mask"])
            logs = F.log_softmax(logits, dim=1)
            ratio = (logs.gather(1, part["action"][:, None])[:, 0] - part["old"]).exp()
            clipped = ratio.clamp(1 - hyper["clip"], 1 + hyper["clip"])
            actor = -torch.min(ratio * part["gain"], clipped * part["gain"]).mean()
            kl = (logs.exp() * (logs - part["reference"])).masked_fill(~part["mask"], 0.0).sum(1).mean()
            loss = (actor + hyper["value_weight"] * F.binary_cross_entropy_with_logits(value, part["target"])
                    + hyper["reference_weight"] * kl)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), hyper["max_grad_norm"])
            optimizer.step()
    policy.eval()
    return {"kl_maestro": kl.item()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RL sulle decisioni")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--start", help="modello di partenza (predefinito: imitation_<ambito>.pt)")
    parser.add_argument("--domain", choices=list(ENCODERS), default="civ", help="ambito da addestrare")
    parser.add_argument("--agent", default="", help="reti (separate da virgola) che giocano gli altri ambiti, senza cambiare")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg, hyper = config["decision"], config["decision"]["rl"]
    folder = Path(cfg["save_dir"])
    imitation = folder / f"imitation_{args.domain}.pt"
    reference = DecisionPolicy.load(imitation)
    policy = DecisionPolicy.load(Path(args.start) if args.start else imitation)
    trained = policy.encoder.types
    others = DecisionAgent.load(p for p in args.agent.split(",") if p)
    if set(others.types) & set(trained):
        raise SystemExit("--agent contiene una rete dell'ambito da addestrare")
    optimizer = torch.optim.Adam(policy.parameters(), lr=hyper["learning_rate"])
    log = Path(cfg["data_dir"]) / f"rl_log_{args.domain}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng()
    deadline, iteration, played, won = time.time() + args.minutes * 60, 0, 0, 0

    def choose(decision: dict) -> int:
        return policy.choose(decision, sample=True) if decision["type"] in trained else others.choose(decision)

    def task(game, seed: int) -> dict:
        decisions, result = game.play(cfg["difficulty"], seed, cfg["opponent"], cfg["max_turns"],
                                      [*trained, *others.types], choose,
                                      make_live_view(config, game.slot, "rl"), cfg["live"]["turns"])
        return {"game": ([d for d in decisions if d["type"] in trained], result)}

    while time.time() < deadline:
        iteration += 1
        torch.set_num_threads(1)  # durante le partite la CPU serve alle JVM
        seeds = rng.integers(hyper["seeds_start"], hyper["seeds_end"], hyper["games_per_update"]).tolist()
        games = [r["game"] for _, r in run_games(config, seeds, task, cfg["workers"])]
        if not games:
            raise RuntimeError("nessuna partita completata")
        torch.set_num_threads(cfg["workers"])
        report = update(policy, optimizer, build_batch(policy, reference, games, hyper["lambda"]), hyper)
        wins = sum(result["won"] for _, result in games)
        played, won = played + len(games), won + wins
        row = {"iteration": iteration, "games": played, "win_rate": wins / len(games),
               "win_rate_total": won / played, **report}
        print({k: round(v, 3) for k, v in row.items()}, flush=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        policy.save(folder / f"rl_{args.domain}_latest.pt")
