"""
PPO sulle decisioni, a partire dall'imitazione.

Un ambito:   python train_decision_rl.py --domain city --agent civ.pt --minutes 60
Più ambiti:  python train_decision_rl.py --domain civ,city --start civ.pt,city.pt --varied --minutes 60
"""

import argparse
import json
import pickle
import time
import zlib
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from src.agents.decision_policy import ENCODERS, DecisionAgent, DecisionPolicy, collate
from src.envs.decision_game import DecisionGame
from src.utils.game_pool import run_games
from src.utils.live_view import make_live_view
from src.utils.pending_games import PendingGames, fingerprint
from src.utils.scenarios import make_scenario, varied_settings


BLOCK = 32  # decisioni valutate insieme: 512 occupano 0,5 GB in più per partita (elenchi di 250 opzioni) e non sono più veloci


def outcome(result: dict, limit: int, defeat: dict) -> float:
    """
    Esito di una partita da 0 a 1: 1 se è vinta, altrimenti una piccola parte per quanto si è resistito e per il piazzamento.

    Args:
        result: esito dato dal motore; "me" e "opp" iniziano col punteggio, nostro e del primo rivale.
        limit: turni previsti dalla partita.
        defeat: `survival` = quota per essere arrivati vivi alla fine (in proporzione ai turni, se eliminati);
            `ranking` = quota aggiuntiva, solo da vivi, in proporzione al punteggio del primo rivale.
    """
    if result["won"]:
        return 1.0
    score, best = result["me"][0], result["opp"][0]
    if score <= 0:  # eliminato
        return defeat["survival"] * min(1.0, result["turn"] / limit)
    return defeat["survival"] + defeat["ranking"] * min(1.0, score / max(best, 1))


def advantages(values: np.ndarray, outcome: float, lam: float) -> np.ndarray:
    """GAE senza sconto: l'unica ricompensa è l'esito della partita (vedi `outcome`), dopo l'ultima decisione."""
    following = np.append(values[1:], outcome)
    result, running = np.zeros_like(values), 0.0
    for t in reversed(range(len(values))):
        running = following[t] - values[t] + lam * running
        result[t] = running
    return result


@torch.no_grad()
def predict(policy: DecisionPolicy, inputs: tuple[torch.Tensor, ...], size: int = BLOCK) -> tuple[torch.Tensor, torch.Tensor]:
    """Come `policy(*inputs)`, ma a blocchi: tutte le decisioni insieme occuperebbero diversi GB."""
    parts = [policy(*(x[i:i + size] for x in inputs)) for i in range(0, len(inputs[0]), size)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def compact(decision: dict, policy: DecisionPolicy) -> dict:
    """Solo ciò che serve all'aggiornamento: le decisioni complete di 64 partite occuperebbero oltre 1 GB."""
    state, ids, features = policy.encoder.encode(decision)
    return {"action": decision["action"], "encoded": (state.astype(np.float16), ids, features.astype(np.float16))}


def pack(data: Any) -> bytes:
    """Comprime decisioni (di una partita o una sola): sono quasi tutte zeri, e quelle di un ciclo intero occuperebbero oltre 2 GB."""
    return zlib.compress(pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL), 1)


def unpack(data: bytes) -> Any:
    """Inverso di `pack`."""
    return pickle.loads(zlib.decompress(data))


@torch.no_grad()
def sample_game(decisions: list[dict], policy: DecisionPolicy, final: float, lam: float, limit: int, rng: np.random.Generator) -> list[dict]:
    """
    Riduce una partita a `limit` decisioni estratte a caso, già con vantaggio e obiettivo calcolati sull'intera partita.

    Serve alle unità: migliaia di decisioni a partita non starebbero in memoria. Va chiamata con la stessa rete che ha giocato.
    """
    rows = [d if "encoded" in d else compact(d, policy) for d in decisions]
    if len(rows) <= limit:
        return rows
    values = win_chances(policy, [r["encoded"] for r in rows])
    gain = advantages(values, final, lam)
    return [{**rows[i], "gain": gain[i], "target": float(np.clip(values[i] + gain[i], 0.0, 1.0))}
            for i in sorted(rng.choice(len(rows), limit, replace=False).tolist())]


@torch.no_grad()
def win_chances(policy: DecisionPolicy, rows: list, size: int = BLOCK) -> np.ndarray:
    """Probabilità di vittoria stimate per decisioni già codificate, unite solo a blocchi."""
    return torch.cat([torch.sigmoid(policy(*collate(rows[i:i + size]))[1])
                      for i in range(0, len(rows), size)]).numpy().astype(np.float64)


@torch.no_grad()
def build_batch(policy: DecisionPolicy, reference: DecisionPolicy, games: Iterable[tuple[list[dict], dict]],
                lam: float, size: int = BLOCK) -> dict:
    """
    Prepara l'aggiornamento dalle partite giocate (decisioni complete, ridotte da `compact` o estratte da `sample_game`).

    Le decisioni restano una per una in "rows", compresse da `pack`: un tensore unico avrebbe per tutte la larghezza
    dell'elenco più lungo. `games` può essere un generatore, così le partite si decomprimono una alla volta.
    """
    encoded, actions, gains, targets, widest = [], [], [], [], 0
    for decisions, result in games:
        if not decisions:
            continue
        rows = [d["encoded"] if "encoded" in d else policy.encoder.encode(d) for d in decisions]
        encoded += [pack(row) for row in rows]
        widest = max(widest, max(len(ids) for _, ids, _ in rows))
        actions += [d["action"] for d in decisions]
        if "gain" in decisions[0]:
            gains.append(np.array([d["gain"] for d in decisions]))
            targets.append(np.array([d["target"] for d in decisions]))
            continue
        values = win_chances(policy, rows)
        gain = advantages(values, float(result.get("outcome", result["won"])), lam)
        gains.append(gain)
        targets.append(np.clip(values + gain, 0.0, 1.0))
    action = torch.tensor(actions)
    old = torch.zeros(len(encoded))
    known = torch.zeros(len(encoded), widest)
    for i in range(0, len(encoded), size):
        inputs = collate([unpack(row) for row in encoded[i:i + size]])
        width = inputs[1].shape[1]
        logs = F.log_softmax(policy(*inputs)[0], dim=1)
        old[i:i + size] = logs.gather(1, action[i:i + size, None])[:, 0]
        known[i:i + size, :width] = F.log_softmax(reference(*inputs)[0], dim=1)
    gain = torch.tensor(np.concatenate(gains), dtype=torch.float32)
    return {"rows": encoded, "action": action, "old": old, "reference": known,
            "gain": (gain - gain.mean()) / (gain.std() + 1e-8),
            "target": torch.tensor(np.concatenate(targets), dtype=torch.float32)}


def update(policy: DecisionPolicy, optimizer: torch.optim.Optimizer, batch: dict,
           hyper: dict, size: int = BLOCK) -> dict[str, float]:
    """
    Alcune epoche di PPO, con penalità per l'allontanamento dal maestro.

    Ogni passo usa `batch_size` decisioni, ma i gradienti si sommano a gruppi di `size`: stesso passo, molta meno memoria.
    """
    policy.train()
    kl = 0.0
    for _ in range(hyper["epochs"]):
        for index in torch.randperm(len(batch["action"])).split(hyper["batch_size"]):
            optimizer.zero_grad()
            kl = 0.0
            for group in index.split(size):
                part = {k: v[group] for k, v in batch.items() if k != "rows"}
                states, ids, features, mask = collate([unpack(batch["rows"][i]) for i in group.tolist()])
                logits, value = policy(states, ids, features, mask)
                logs = F.log_softmax(logits, dim=1)
                ratio = (logs.gather(1, part["action"][:, None])[:, 0] - part["old"]).exp()
                clipped = ratio.clamp(1 - hyper["clip"], 1 + hyper["clip"])
                actor = -torch.min(ratio * part["gain"], clipped * part["gain"]).mean()
                distance = (logs.exp() * (logs - part["reference"][:, :mask.shape[1]])).masked_fill(~mask, 0.0).sum(1).mean()
                loss = (actor + hyper["value_weight"] * F.binary_cross_entropy_with_logits(value, part["target"])
                        + hyper["reference_weight"] * distance)
                share = len(group) / len(index)
                (loss * share).backward()
                kl += distance.item() * share
            torch.nn.utils.clip_grad_norm_(policy.parameters(), hyper["max_grad_norm"])
            optimizer.step()
    policy.eval()
    return {"kl_maestro": kl}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RL sulle decisioni")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--start", help="modelli di partenza separati da virgola (predefinito: imitation_<ambito>.pt)")
    parser.add_argument("--domain", default="civ", help=f"ambiti da addestrare insieme, separati da virgola ({', '.join(ENCODERS)})")
    parser.add_argument("--agent", default="", help="reti (separate da virgola) che giocano gli altri ambiti, senza cambiare")
    parser.add_argument("--varied", action="store_true", help="civiltà, avversari e mappe varie (decision.scenarios) invece del duello fisso")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg, hyper = config["decision"], config["decision"]["rl"]
    folder = Path(cfg["save_dir"])
    domains = args.domain.split(",")
    if not set(domains) <= set(ENCODERS):
        raise SystemExit(f"ambiti validi: {', '.join(ENCODERS)}")
    references = {d: DecisionPolicy.load(folder / f"imitation_{d}.pt") for d in domains}
    policies = dict(references)
    for path in filter(None, (args.start or "").split(",")):
        loaded = DecisionPolicy.load(Path(path))
        if loaded.encoder.domain not in domains:
            raise SystemExit(f"--start contiene una rete di un ambito non addestrato: {path}")
        policies[loaded.encoder.domain] = loaded
    game = DecisionGame.from_config(config)
    try:
        vocabulary = game.vocabulary((cfg.get("mod") or {}).get("name") if args.varied else None)
    finally:
        game.close()
    policies = {d: p.extended(vocabulary) for d, p in policies.items()}
    references = {d: p.extended(vocabulary) for d, p in references.items()}
    owner = {kind: p for p in policies.values() for kind in p.encoder.types}
    trained = list(owner)
    others = DecisionAgent.load(p for p in args.agent.split(",") if p)
    if set(others.types) & set(trained):
        raise SystemExit("--agent contiene una rete dell'ambito da addestrare")
    optimizers = {d: torch.optim.Adam(p.parameters(), lr=hyper["learning_rate"]) for d, p in policies.items()}
    log = Path(cfg["data_dir"]) / f"rl_log_{'+'.join(domains)}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    pending = PendingGames(Path(cfg["data_dir"]) / f"rl_ciclo_{'+'.join(domains)}")
    rng = np.random.default_rng()
    deadline, iteration, played, won = time.time() + args.minutes * 60, 0, 0, 0

    def choose(decision: dict) -> int:
        return (owner[decision["type"]].choose(decision, sample=True) if decision["type"] in owner
                else others.choose(decision))

    def keep(decision: dict) -> Optional[dict]:
        policy = owner.get(decision["type"])
        return {"type": decision["type"], **compact(decision, policy)} if policy else None

    def task(game, seed: int) -> dict:
        scenario = make_scenario(varied_settings(cfg), seed) if args.varied else None
        decisions, result = game.play(cfg["difficulty"], seed, cfg["opponent"], cfg["max_turns"],
                                      [*trained, *others.types], choose,
                                      make_live_view(config, game.slot, "rl"), cfg["live"]["turns"],
                                      scenario, keep)
        limit = (scenario and scenario.max_turns) or cfg["max_turns"]
        result = {**result, "outcome": outcome(result, limit, hyper["defeat"])}
        return {"game": ({domain: pack(sample_game([d for d in decisions if d["type"] in policy.encoder.types], policy, result["outcome"],
                                                   hyper["lambda"], hyper["max_decisions"], np.random.default_rng(seed)))
                          for domain, policy in policies.items()}, result)}

    while time.time() < deadline:
        iteration += 1
        torch.set_num_threads(1)  # durante le partite la CPU serve alle JVM
        seeds = rng.integers(hyper["seeds_start"], hyper["seeds_end"], hyper["games_per_update"]).tolist()
        seeds, done = pending.begin(fingerprint(policies.values()), seeds)
        if done:
            print(f"riprese {len(done)} partite del ciclo interrotto", flush=True)
        for seed, r in run_games(config, [seed for seed in seeds if seed not in done], task, cfg["workers"]):
            done[seed] = r["game"]
            pending.add(seed, r["game"])
        games = list(done.values())
        del done
        if not games:
            raise RuntimeError("nessuna partita completata")
        torch.set_num_threads(cfg["workers"])
        report = {}
        for domain, policy in policies.items():
            batch = build_batch(policy, references[domain], ((unpack(decisions[domain]), result) for decisions, result in games),
                                hyper["lambda"])
            kl = update(policy, optimizers[domain], batch, hyper)["kl_maestro"]
            report["kl_maestro" if len(domains) == 1 else f"kl_{domain}"] = kl
            policy.save(folder / f"rl_{domain}_latest.pt")
            del batch  # prima di preparare quello dell'ambito dopo
        pending.clear()
        wins = sum(result["won"] for _, result in games)
        played, won = played + len(games), won + wins
        finished = len(games)
        row = {"iteration": iteration, "games": played, "win_rate": wins / finished,
               "win_rate_total": won / played, "outcome": sum(result["outcome"] for _, result in games) / finished,
               "eliminated": sum(result["me"][0] <= 0 for _, result in games) / finished, **report}
        del games  # altrimenti restano in RAM mentre si giocano le partite del ciclo dopo
        print({k: round(v, 3) for k, v in row.items()}, flush=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
