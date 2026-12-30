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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from src.agents.decision_policy import ENCODERS, DecisionAgent, DecisionPolicy, collate
from src.agents.sight import Look, View, detach_views
from src.envs.decision_game import DecisionGame
from src.utils.game_pool import run_games_apart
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
    state, ids, features, *look = decision.get("encoded") or policy.encode(decision)
    return {"action": decision["action"], "teacher": decision.get("teacher", -1),
            "encoded": (state.astype(np.float16), ids, features.astype(np.float16), *look)}


def pack(data: Any) -> bytes:
    """Comprime decisioni (di una partita o una sola): sono quasi tutte zeri, e quelle di un ciclo intero occuperebbero oltre 2 GB."""
    return zlib.compress(pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL), 1)


def unpack(data: bytes) -> Any:
    """Inverso di `pack`."""
    return pickle.loads(zlib.decompress(data))


def restore(row: tuple, views: list[View]) -> tuple:
    """Decisione codificata con la sua vista al posto del numero lasciato da `detach_views`."""
    *encoded, look = row
    return (*encoded, look._replace(view=views[look.view])) if isinstance(look, Look) and isinstance(look.view, int) else row


class GameSample:
    """
    Campione casuale di al massimo `limit` decisioni di una partita, raccolto mentre si gioca.

    Tutte le decisioni sulle unità di una partita occuperebbero centinaia di MB: di quelle non estratte resta solo la
    vittoria stimata, che serve ai vantaggi.
    """

    def __init__(self, limit: int, rng: np.random.Generator) -> None:
        self._limit, self._rng = limit, rng
        self._values: list[float] = []
        self._rows: dict[int, dict] = {}  # posizione nella partita -> decisione ridotta
        self._slots: list[int] = []

    def add(self, decision: dict, policy: DecisionPolicy) -> None:
        """Aggiunge la prossima decisione, presa da `policy`: ognuna ha la stessa probabilità di restare."""
        position = len(self._values)
        value = decision.get("value")
        self._values.append(float(win_chances(policy, [policy.encode(decision)])[0]) if value is None else value)
        if position < self._limit:
            self._slots.append(position)
        else:
            slot = int(self._rng.integers(position + 1))
            if slot >= self._limit:
                return
            del self._rows[self._slots[slot]]
            self._slots[slot] = position
        self._rows[position] = compact(decision, policy)

    def finish(self, final: float, lam: float) -> list[dict]:
        """Decisioni estratte, in ordine di gioco, con vantaggio e obiettivo calcolati sull'intera partita finita con esito `final`."""
        values = np.array(self._values)
        gain = advantages(values, final, lam)
        return [{**self._rows[i], "gain": gain[i], "target": float(np.clip(values[i] + gain[i], 0.0, 1.0))} for i in sorted(self._rows)]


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
def build_batch(policy: DecisionPolicy, reference: DecisionPolicy, games: Iterable[tuple],
                lam: float, size: int = BLOCK) -> dict:
    """
    Prepara l'aggiornamento dalle partite giocate (decisioni complete, ridotte da `compact` o estratte da `sample_game`).

    Ogni partita è (decisioni, esito) oppure (decisioni, esito, viste a cui si riferiscono le decisioni).
    Le decisioni restano una per una in "rows", compresse da `pack`: un tensore unico avrebbe per tutte la larghezza
    dell'elenco più lungo. `games` può essere un generatore, così le partite si decomprimono una alla volta.
    """
    encoded, actions, gains, targets, outcomes, origin, widest = [], [], [], [], [], [], 0
    views: list[View] = []
    for number, (decisions, result, *seen) in enumerate(games):
        if not decisions:
            continue
        rows = [restore(d["encoded"], *seen) if seen else d["encoded"] if "encoded" in d else policy.encode(d) for d in decisions]
        encoded += [pack(row["encoded"]) for row in detach_views([{"encoded": row} for row in rows], views)]
        widest = max(widest, max(len(row[1]) for row in rows))
        actions += [d["action"] for d in decisions]
        outcomes += [float(result.get("outcome", result["won"]))] * len(decisions)
        origin += [number] * len(decisions)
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
        inputs = collate([restore(unpack(row), views) for row in encoded[i:i + size]])
        width = inputs[1].shape[1]
        logs = F.log_softmax(policy(*inputs)[0], dim=1)
        old[i:i + size] = logs.gather(1, action[i:i + size, None])[:, 0]
        known[i:i + size, :width] = F.log_softmax(reference(*inputs)[0], dim=1)
    gain = torch.tensor(np.concatenate(gains), dtype=torch.float32)
    return {"rows": encoded, "views": views, "action": action, "old": old, "reference": known, "outcome": torch.tensor(outcomes),
            "game": torch.tensor(origin),
            "gain": (gain - gain.mean()) / (gain.std() + 1e-8),
            "target": torch.tensor(np.concatenate(targets), dtype=torch.float32)}


def _flat_gradient(policy: DecisionPolicy) -> torch.Tensor:
    """Gradienti di tutta la rete in un solo vettore; li azzera."""
    flat = torch.cat([(torch.zeros_like(w) if w.grad is None else w.grad).flatten() for w in policy.parameters()])
    policy.zero_grad()
    return flat


def _skill(chance: torch.Tensor, outcome: torch.Tensor) -> float:
    """1 = previsione perfetta dell'esito, 0 = come dire sempre l'esito medio, sotto zero = peggio."""
    return 1.0 - ((chance - outcome) ** 2).mean().item() / max(outcome.var(unbiased=False).item(), 1e-8)


def signals(policy: DecisionPolicy, batch: dict, hyper: dict, size: int = BLOCK) -> dict[str, float]:
    """
    Indicatori di apprendimento, da misurare prima di `update`: le partite del ciclo sono ancora nuove per la rete.

    - skill: quanto la stima di vittoria prevede l'esito vero (`_skill`)
    - entropy: incertezza nelle scelte, da 0 (sempre sicura) a 1 (a caso)
    - push, brake: forza con cui le partite e il freno verso il maestro spostano la rete
    - agreement: accordo (coseno) tra le spinte di due gruppi di partite diverse; vicino a 0 la spinta è quasi solo rumore
    - skill_blind, sight_use: solo se la rete vede; previsione senza la vista, e quota di scelte che cambia nascondendola

    Usa `measure_decisions` decisioni estratte a caso; 0 o assente = nessuna misura.
    """
    count = hyper.get("measure_decisions", 0) // 2
    order = torch.randperm(len(batch["action"]))
    halves = [order[batch["game"][order] % 2 == side][:count] for side in (0, 1)]
    if not all(len(half) for half in halves):  # nessuna misura richiesta, o una partita sola
        return {}
    index = torch.cat(halves)
    sees = policy.sight is not None and bool(batch["views"])
    chances, blind, uncertainty, change = [], [], [], []
    push, brake = [], torch.zeros(sum(w.numel() for w in policy.parameters()))
    policy.zero_grad()
    for half in halves:
        actor_total = torch.zeros_like(brake)
        for group in half.split(size):
            inputs = collate([restore(unpack(batch["rows"][i]), batch["views"]) for i in group.tolist()])
            mask, share = inputs[3], len(group) / len(half)
            logits, value = policy(*inputs)
            logs = F.log_softmax(logits, dim=1)
            ratio = (logs.gather(1, batch["action"][group, None])[:, 0] - batch["old"][group]).exp()
            distance = (logs.exp() * (logs - batch["reference"][group, :mask.shape[1]])).masked_fill(~mask, 0.0).sum(1).mean()
            (-(ratio * batch["gain"][group]).mean() * share).backward(retain_graph=True)
            actor_total += _flat_gradient(policy)
            (hyper["reference_weight"] * distance * share / 2).backward()
            brake += _flat_gradient(policy)
            with torch.no_grad():
                options = mask.sum(1)
                entropy = -(logs.exp() * logs).masked_fill(~mask, 0.0).sum(1)
                uncertainty.append((entropy / options.clamp(min=2).log())[options > 1])
                chances.append(torch.sigmoid(value))
                if sees:
                    hidden_logits, hidden_value = policy(*inputs[:4])
                    blind.append(torch.sigmoid(hidden_value))
                    change.append((logs.exp() - F.softmax(hidden_logits, dim=1)).abs().sum(1) / 2)
        push.append(actor_total)
    outcome = batch["outcome"][index]
    uncertain = torch.cat(uncertainty)
    result = {"skill": _skill(torch.cat(chances).detach(), outcome), "entropy": uncertain.mean().item() if len(uncertain) else 0.0,
              "push": ((push[0] + push[1]) / 2).norm().item(), "brake": brake.norm().item(),
              "agreement": F.cosine_similarity(push[0], push[1], dim=0).item()}
    if sees:
        result |= {"skill_blind": _skill(torch.cat(blind), outcome), "sight_use": torch.cat(change).mean().item()}
    return result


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
            rows = {i: restore(unpack(batch["rows"][i]), batch["views"]) for i in index.tolist()}
            if batch["views"]:  # mappe di misura simile insieme: il passo è lo stesso, con meno spazio vuoto da calcolare
                index = torch.tensor(sorted(rows, key=lambda i: rows[i][3].view.height * rows[i][3].view.width))
            for group in index.split(size):
                part = {k: v[group] for k, v in batch.items() if k not in ("rows", "views")}
                inputs = collate([rows[i] for i in group.tolist()])
                mask = inputs[3]
                logits, value = policy(*inputs)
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


def game_player(config: dict, payload: bytes) -> Callable[[DecisionGame, int], dict]:
    """
    Compito di un processo delle partite: gioca con le reti ricevute e restituisce le decisioni già ridotte.

    Args:
        payload: pickle di (reti da addestrare per ambito, reti degli altri ambiti, partite varie?) e, se serve, altri tipi da chiedere al motore.
    """
    torch.set_num_threads(1)  # durante le partite la CPU serve alle JVM
    cfg, hyper = config["decision"], config["decision"]["rl"]
    policies, others, varied, *extra = pickle.loads(payload)
    others = DecisionAgent(others)
    owner = {kind: p for p in policies.values() for kind in p.encoder.types}
    views = ["view"] if any(p.sight is not None for p in policies.values()) else []
    types = list(dict.fromkeys([*owner, *others.types, *views, *(extra[0] if extra else [])]))

    def choose(decision: dict) -> int:
        policy = owner.get(decision["type"])
        return policy.choose(decision, sample=True, remember=True) if policy else others.choose(decision)

    def task(game: DecisionGame, seed: int) -> dict:
        samples = {domain: GameSample(hyper["max_decisions"], np.random.default_rng(seed)) for domain in policies}

        def keep(decision: dict) -> None:
            policy = owner.get(decision["type"])
            if policy:
                samples[policy.encoder.domain].add(decision, policy)

        scenario = make_scenario(varied_settings(cfg), seed) if varied else None
        _, result = game.play(cfg["difficulty"], seed, cfg["opponent"], cfg["max_turns"], types, choose,
                                      make_live_view(config, game.slot, "rl"), cfg["live"]["turns"], scenario, keep)
        limit = (scenario and scenario.max_turns) or cfg["max_turns"]
        result = {**result, "outcome": outcome(result, limit, hyper["defeat"])}
        seen: list[View] = []
        packed = {domain: pack(detach_views(sample.finish(result["outcome"], hyper["lambda"]), seen)) for domain, sample in samples.items()}
        return {"game": (packed, result, seen)}

    return task


def train_domains(policies: dict[str, DecisionPolicy], references: dict[str, DecisionPolicy], optimizers: dict[str, torch.optim.Optimizer],
                  games: list[tuple], hyper: dict) -> dict[str, dict[str, float]]:
    """
    Aggiorna una rete per ambito, `update_workers` insieme con `update_threads` thread ciascuna: le reti sono piccole e
    indipendenti, e molti thread su una sola rendono poco.

    Args:
        games: (decisioni compresse per ambito, esito, viste) di ogni partita.

    Returns:
        Per ogni ambito, distanza dal maestro ("kl") e indicatori di `signals`.
    """
    def train(domain: str) -> dict[str, float]:
        torch.set_num_threads(hyper["update_threads"])  # vale per il thread che la chiama
        batch = build_batch(policies[domain], references[domain], ((unpack(decisions[domain]), result, seen) for decisions, result, seen in games),
                            hyper["lambda"])
        measured = signals(policies[domain], batch, hyper)
        return {"kl": update(policies[domain], optimizers[domain], batch, hyper)["kl_maestro"], **measured}

    with ThreadPoolExecutor(hyper["update_workers"]) as pool:
        return dict(zip(policies, pool.map(train, policies)))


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
    policies = {d: p.extended(vocabulary, hyper["sight_channels"]) for d, p in policies.items()}
    references = {d: p.extended(vocabulary) for d, p in references.items()}
    others = [DecisionPolicy.load(Path(p)) for p in args.agent.split(",") if p]
    if {p.encoder.domain for p in others} & set(domains):
        raise SystemExit("--agent contiene una rete dell'ambito da addestrare")
    optimizers = {d: torch.optim.Adam([{"params": [w for name, w in p.named_parameters() if not name.startswith("sight.")]},
                                       {"params": [w for name, w in p.named_parameters() if name.startswith("sight.")], "lr": hyper["sight_learning_rate"]}],
                                      lr=hyper["learning_rate"]) for d, p in policies.items()}
    log = Path(cfg["data_dir"]) / f"rl_log_{'+'.join(domains)}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    pending = PendingGames(Path(cfg["data_dir"]) / f"rl_ciclo_{'+'.join(domains)}")
    rng = np.random.default_rng()
    deadline, iteration, played, won = time.time() + args.minutes * 60, 0, 0, 0

    while time.time() < deadline:
        iteration += 1
        seeds = rng.integers(hyper["seeds_start"], hyper["seeds_end"], hyper["games_per_update"]).tolist()
        seeds, done = pending.begin(fingerprint(policies.values()), seeds)
        if done:
            print(f"riprese {len(done)} partite del ciclo interrotto", flush=True)
        for seed, r in run_games_apart(config, [seed for seed in seeds if seed not in done], game_player,
                                       pickle.dumps((policies, others, args.varied)), cfg["workers"]):
            done[seed] = r["game"]
            pending.add(seed, r["game"])
        games = list(done.values())
        del done
        if not games:
            raise RuntimeError("nessuna partita completata")
        report = {"kl_maestro" if len(domains) == 1 and name == "kl" else name if len(domains) == 1 else f"{name}_{domain}": value
                  for domain, values in train_domains(policies, references, optimizers, games, hyper).items() for name, value in values.items()}
        for domain, policy in policies.items():
            policy.save(folder / f"rl_{domain}_latest.pt")
        pending.clear()
        wins = sum(result["won"] for _, result, _ in games)
        played, won = played + len(games), won + wins
        finished = len(games)
        row = {"iteration": iteration, "games": played, "win_rate": wins / finished,
               "win_rate_total": won / played, "outcome": sum(result["outcome"] for _, result, _ in games) / finished,
               "eliminated": sum(result["me"][0] <= 0 for _, result, _ in games) / finished, **report}
        del games  # altrimenti restano in RAM mentre si giocano le partite del ciclo dopo
        print({k: round(v, 3) for k, v in row.items()}, flush=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
