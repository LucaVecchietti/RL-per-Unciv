"""
Insegna alla vista a leggere la mappa, prima del RL: python train_sight.py --agent civ.pt,city.pt --games 250 --out lettura

L'agente gioca, e a ogni decisione il motore dice anche cosa avrebbe scelto l'AI integrata. La vista impara ciò che,
di quelle scelte e dell'esito, le reti senza mappa non sanno prevedere. Il resto delle reti non cambia.

ATTENZIONE: così com'è peggiora le reti già migliorate dal RL (dal 40% al 3% di vittorie, 30/12/2026): la vista è regolata sulla
rete del maestro e, montata su quella del RL, ne cambia molte scelte. Non usarla prima di aver aggiunto un vincolo su quelle scelte.
"""

import argparse
import copy
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, NamedTuple, Optional, Sequence

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from src.agents.decision_policy import DecisionPolicy, collate
from src.agents.sight import Look, SightNet, View
from src.utils.game_pool import run_games_apart
from train_decision_rl import BLOCK, game_player, pack, restore, unpack


class Lessons(NamedTuple):
    """Decisioni di un ambito: compresse una per una, con scelta del maestro (-1 = nessuna), esito e numero della partita."""

    rows: list[bytes]
    teacher: torch.Tensor
    outcome: torch.Tensor
    game: torch.Tensor


class _Once(nn.Module):
    """La stessa vista usata da due reti sulle stesse decisioni: la mappa si elabora una volta sola."""

    def __init__(self, sight: SightNet) -> None:
        super().__init__()
        self.sight, self._looks, self._seen = sight, None, None

    def forward(self, looks: Sequence[Look], options: int) -> tuple[torch.Tensor, torch.Tensor]:
        if looks is not self._looks:
            self._looks, self._seen = looks, self.sight(looks, options)
        return self._seen

    def forget(self) -> None:
        """Da chiamare quando cambiano i pesi, o per liberare la memoria."""
        self._looks = self._seen = None


def gather(games: Iterable[tuple], domains: Sequence[str], limit: int, seed: int = 0) -> tuple[dict[str, Lessons], list[View]]:
    """
    Riunisce le partite di `game_player`: lezioni per ambito e viste a cui si riferiscono.

    Args:
        limit: decisioni tenute per partita e per ambito, estratte a caso tra quelle con una vera scelta.
    """
    rng = np.random.default_rng(seed)
    views: list[View] = []
    found: dict[str, tuple[list, list, list, list]] = {d: ([], [], [], []) for d in domains}
    for number, (packed, result, seen) in enumerate(games):
        for domain in domains:
            rows = [r for r in unpack(packed[domain]) if len(r["encoded"][1]) > 1 and isinstance(r["encoded"][-1], Look)]
            if len(rows) > limit:
                rows = [rows[i] for i in sorted(rng.choice(len(rows), limit, replace=False).tolist())]
            encoded, teacher, outcome, game = found[domain]
            for row in rows:
                *inputs, look = row["encoded"]
                encoded.append(pack((*inputs, look._replace(view=look.view + len(views)))))
                teacher.append(row["teacher"])
                outcome.append(float(result["won"]))
                game.append(number)
        views += seen
    return {d: Lessons(rows, torch.tensor(t), torch.tensor(o), torch.tensor(g)) for d, (rows, t, o, g) in found.items()}, views


def _losses(teacher_net: DecisionPolicy, policy: DecisionPolicy, lessons: Lessons, views: list[View], group: torch.Tensor,
            blind: bool = False) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """(somma delle perdite di imitazione, somma di quelle sull'esito, scelte uguali al maestro, decisioni con maestro)."""
    inputs = collate([restore(unpack(lessons.rows[i]), views) for i in group.tolist()])
    if blind:
        inputs = inputs[:4]
    logits, target = teacher_net(*inputs)[0], lessons.teacher[group]
    known = target >= 0
    imitation = F.cross_entropy(logits[known], target[known], reduction="sum") if known.any() else logits.sum() * 0.0
    value = F.binary_cross_entropy_with_logits(policy(*inputs)[1], lessons.outcome[group], reduction="sum")
    return imitation, value, int((logits.argmax(1) == target)[known].sum()), int(known.sum())


def teach(policy: DecisionPolicy, imitation: DecisionPolicy, lessons: Lessons, views: list[View], hyper: dict, name: str = "") -> list[dict[str, float]]:
    """
    Addestra solo `policy.sight`, e la lascia com'era nel momento migliore sulle partite tenute da parte.

    L'imitazione si misura sulla rete del maestro e l'esito su `policy`: così la vista non riporta `policy`, già
    migliorata dal RL, a giocare come il maestro.

    Returns:
        Misure sulle partite tenute da parte: senza vista, con quella iniziale, poi dopo ogni epoca.
    """
    imitation = imitation.extended(policy.encoder.vocabulary)
    if imitation.encoder.index != policy.encoder.index or imitation.encoder.state_labels() != policy.encoder.state_labels():
        raise ValueError(f"{name}: la rete del maestro non legge gli stessi ingressi")
    student = copy.deepcopy(policy)
    shared = _Once(student.sight)
    for net in (imitation, student):
        net.requires_grad_(False)
        net.sight = shared
    shared.requires_grad_(True)
    step = round(1 / hyper["validation_fraction"])
    held = lessons.game % step == 0
    train, valid = (~held).nonzero()[:, 0], held.nonzero()[:, 0]
    if not len(train) or not len(valid):
        raise ValueError(f"{name}: servono più partite")

    @torch.no_grad()
    def measure(blind: bool = False) -> dict[str, float]:
        shared.forget()
        parts = [_losses(imitation, student, lessons, views, group, blind) for group in valid.split(BLOCK)]
        shared.forget()
        choices, value = max(sum(p[3] for p in parts), 1), sum(p[1].item() for p in parts) / len(valid)
        loss = sum(p[0].item() for p in parts) / choices
        return {"imitation": loss, "agree": sum(p[2] for p in parts) / choices, "value": value, "total": loss + hyper["value_weight"] * value}

    history = [measure(blind=True), measure()]
    best, stale = history[1]["total"], 0
    optimizer = torch.optim.Adam(shared.parameters(), lr=hyper["learning_rate"])
    for epoch in range(hyper["epochs"]):
        for batch in train[torch.randperm(len(train))].split(hyper["batch_size"]):
            optimizer.zero_grad()
            choices = max(int((lessons.teacher[batch] >= 0).sum()), 1)
            for group in batch.split(BLOCK):
                copied, value, _, _ = _losses(imitation, student, lessons, views, group)
                (copied / choices + hyper["value_weight"] * value / len(batch)).backward()
                shared.forget()
            optimizer.step()
        history.append(measure())
        print(name, epoch + 1, {k: round(v, 4) for k, v in history[-1].items()}, flush=True)
        if history[-1]["total"] < best:
            best, stale = history[-1]["total"], 0
            policy.sight.load_state_dict(shared.sight.state_dict())
        else:
            stale += 1
            if stale >= hyper["patience"]:
                break
    return history


def record(config: dict, policies: dict[str, DecisionPolicy], count: int, folder: Path) -> list[Path]:
    """Gioca le partite che mancano, varie come quelle del RL, e restituisce i file di tutte."""
    folder.mkdir(parents=True, exist_ok=True)
    start = config["decision"]["sight_lessons"]["seeds_start"]
    missing = [seed for seed in range(start, start + count) if not (folder / f"{seed}.pkl").exists()]
    print(f"{count - len(missing)} partite già giocate, {len(missing)} da giocare", flush=True)
    if missing:
        asked = [kind for p in policies.values() for kind in p.encoder.recorded]  # per le unità il maestro va chiesto a parte
        payload = pickle.dumps((policies, [], True, asked))
        for n, (seed, r) in enumerate(run_games_apart(config, missing, game_player, payload, config["decision"]["workers"]), 1):
            partial = folder / f"{seed}.tmp"  # mai un file a metà col nome definitivo
            partial.write_bytes(pickle.dumps(r["game"], protocol=pickle.HIGHEST_PROTOCOL))
            partial.replace(folder / f"{seed}.pkl")
            if n % 20 == 0:
                print(f"{n}/{len(missing)} partite", flush=True)
    return [path for seed in range(start, start + count) if (path := folder / f"{seed}.pkl").exists()]


def main(arguments: Optional[Sequence[str]] = None) -> None:
    """Registra le partite, insegna a ogni rete e salva `<out>_<ambito>.pt`."""
    parser = argparse.ArgumentParser(description="Lezioni di lettura della mappa")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--agent", required=True, help="reti di partenza, con la vista, separate da virgola")
    parser.add_argument("--games", type=int, default=250)
    parser.add_argument("--out", default="lettura", help="nome delle reti prodotte")
    args = parser.parse_args(arguments)
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg, hyper, rl = config["decision"], config["decision"]["sight_lessons"], config["decision"]["rl"]
    save = Path(cfg["save_dir"])
    policies = {p.encoder.domain: p for p in map(DecisionPolicy.load, map(Path, args.agent.split(",")))}
    if any(p.sight is None for p in policies.values()):
        raise SystemExit("--agent contiene una rete senza vista")
    paths = record(config, policies, args.games, Path(cfg["data_dir"]) / f"sight_{args.out}")
    lessons, views = gather((pickle.loads(path.read_bytes()) for path in paths), list(policies), hyper["decisions_per_game"])

    def study(domain: str) -> list[dict[str, float]]:
        torch.set_num_threads(rl["update_threads"])  # vale per il thread che la chiama
        history = teach(policies[domain], DecisionPolicy.load(save / f"imitation_{domain}.pt"), lessons[domain], views, hyper, domain)
        policies[domain].save(save / f"{args.out}_{domain}.pt")
        return history

    with ThreadPoolExecutor(rl["update_workers"]) as pool:
        for domain, history in zip(policies, pool.map(study, policies)):
            best = min(history[1:], key=lambda m: m["total"])
            print(domain, {k: [round(m[k], 4) for m in (history[0], history[1], best)] for k in ("imitation", "agree", "value")},
                  "(senza vista, vista di partenza, migliore)", flush=True)


if __name__ == "__main__":
    main()
