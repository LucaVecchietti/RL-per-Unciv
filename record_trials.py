"""
Confronti per la rete madre: python record_trials.py --agent civ.pt,city.pt --games 100 --out madre

Da una partita salvata a inizio turno si gioca avanti una volta con le scelte delle reti (il riferimento) e poi altre volte
cambiando una sola decisione. Dallo stesso file il motore ripete quasi sempre la stessa partita: la differenza viene dalla scelta.
"""

import argparse
import pickle
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Sequence, TypeVar

import numpy as np
import torch
import yaml

from src.agents.decision_policy import DecisionPolicy, collate
from src.agents.sight import detach_views
from src.envs.decision_game import DecisionGame, EngineError
from src.utils.game_pool import run_games_apart
from src.utils.scenarios import make_scenario, varied_settings
from train_decision_rl import compact, pack

T = TypeVar("T")


class Step(NamedTuple):
    """Una decisione del turno di riferimento: come riconoscerla, cosa è stato scelto e la decisione ridotta (vuota se la rete non la sa valutare)."""

    turn: int
    kind: str
    options: tuple[str, ...]
    action: int
    row: dict

    def matches(self, decision: dict) -> bool:
        """È la stessa domanda, con le stesse opzioni?"""
        return decision["type"] == self.kind and tuple(option[0] for option in decision["options"]) == self.options


class Diverged(Exception):
    """La partita ripresa non fa le stesse domande del riferimento: il confronto non vale."""


class Watcher:
    """Raccoglie, turno per turno, le vittorie stimate dalle reti e le classifiche."""

    def __init__(self, domain_of: dict[str, str]) -> None:
        self._domain_of = domain_of
        self._values: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._ranks: dict[int, tuple] = {}

    def see(self, decision: dict) -> None:
        """Aggiunge una decisione già presa con `remember`."""
        if "value" in decision:
            self._values[decision["turn"]][self._domain_of[decision["type"]]].append(decision["value"])
            self._ranks[decision["turn"]] = (decision["me"], decision["opp"], decision["cities"])

    def measure(self, start: int, horizons: Sequence[int], window: int, result: dict) -> Optional[dict[int, dict]]:
        """
        Situazione a ogni orizzonte (in turni Quick da `start`), media degli ultimi `window` turni; None se manca qualcosa.

        Se la partita è finita prima vale l'esito: {"ended": True, "won": ..., "winner": ..., "victory": ..., "turn": ultimo turno visto}.
        """
        ended = bool(result["winner"]) or result["me"][0] <= 0
        last = max(self._values, default=start)
        found = {}
        for horizon in horizons:
            turns = [t for t in self._values if start + horizon - window < t <= start + horizon]
            if ended and last < start + horizon:
                found[horizon] = {"ended": True, "won": bool(result["won"]), "winner": result["winner"], "victory": result.get("type", ""), "turn": last}
            elif not turns:
                return None
            else:
                domains = {domain for t in turns for domain in self._values[t]}
                values = {d: float(np.mean([v for t in turns for v in self._values[t].get(d, [])])) for d in domains}
                me, opp, cities = self._ranks[max(turns)]
                found[horizon] = {"ended": False, "values": values, "me": me, "opp": opp, "cities": cities}
        return found


def pick(steps: Sequence[Step], domain_of: dict[str, str], count: int, rng: np.random.Generator) -> list[int]:
    """Posizioni di `count` decisioni con una vera scelta, ambiti a rotazione: altrimenti sarebbero quasi tutte unità."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, step in enumerate(steps):
        if len(step.options) > 1 and "encoded" in step.row:
            groups[domain_of[step.kind]].append(i)
    for group in groups.values():
        rng.shuffle(group)
    chosen: list[int] = []
    order = list(groups)
    rng.shuffle(order)
    while len(chosen) < count and any(groups.values()):
        chosen += [groups[domain].pop() for domain in order if groups[domain]]
    return chosen[:count]


def alternative(step: Step, share: float, rng: np.random.Generator) -> int:
    """Un'opzione diversa da quella presa: con probabilità `share` tra quelle che la rete ritiene plausibili, altrimenti a caso."""
    others = [i for i in range(len(step.options)) if i != step.action]
    if rng.random() < share:
        chances = np.asarray(step.row["chances"], dtype=np.float64)[others]
        if chances.sum() > 1e-6:
            return int(rng.choice(others, p=chances / chances.sum()))
    return int(rng.choice(others))


def reach(horizons: Sequence[int], share: float, rng: np.random.Generator) -> list[int]:
    """Scalini da misurare partendo da un salvataggio: tutti con probabilità `share`, altrimenti tutti tranne il più lontano."""
    steps = sorted(horizons)
    return steps if len(steps) == 1 or rng.random() < share else steps[:-1]


def write(path: Path, value: object) -> None:
    """Scrive `value` in `path` senza lasciare mai un file a metà col nome definitivo."""
    partial = path.with_name(path.name + ".tmp")
    partial.write_bytes(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
    partial.replace(path)


def kept(path: Path, make: Callable[[], T]) -> T:
    """Il risultato già scritto in `path`, altrimenti quello di `make`, che viene scritto: una raccolta interrotta riprende da lì."""
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = make()
    write(path, value)
    return value


def trial_player(config: dict, payload: bytes) -> Callable[[DecisionGame, int], dict]:
    """Compito di un processo: gioca una partita, ne salva dei turni e vi fa i confronti. `payload`: pickle di (reti, cartella dei risultati)."""
    torch.set_num_threads(1)
    cfg, hyper = config["decision"], config["decision"]["trials"]
    policies, folder = pickle.loads(payload)
    owner = {kind: policy for policy in policies for kind in policy.encoder.types}
    domain_of = {kind: policy.encoder.domain for kind, policy in owner.items()}
    types = [*owner, *(["view"] if any(p.sight is not None for p in policies) else [])]

    def answer(decision: dict) -> int:
        return owner[decision["type"]].choose(decision, remember=True)

    def reference_turn(game: DecisionGame, path: Path, turn: int) -> list[Step]:
        steps: list[Step] = []

        @torch.no_grad()
        def note(decision: dict) -> None:
            policy = owner[decision["type"]]
            row = {}
            if "encoded" in decision:
                chances = torch.softmax(policy(*collate([decision["encoded"]]))[0][0], 0).tolist()
                row = {**compact(decision, policy), "chances": chances}
            steps.append(Step(decision["turn"], decision["type"], tuple(o[0] for o in decision["options"]), decision["action"], row))

        game.resume(path, turn + 1, types, answer, note)
        return steps

    def follow(game: DecisionGame, path: Path, until: int, start: int, steps: Sequence[Step], position: int, action: int,
               horizons: Sequence[int]) -> Optional[dict]:
        """Rifà le scelte di `steps` fino a `position`, lì prende `action`, poi continua con le reti."""
        watcher, seen = Watcher(domain_of), 0

        def choose(decision: dict) -> int:
            nonlocal seen
            index, seen = seen, seen + 1
            if index <= position:
                if not steps[index].matches(decision):
                    raise Diverged
                return action if index == position else steps[index].action
            chosen = answer(decision)
            watcher.see(decision)
            return chosen

        _, result = game.resume(path, until, types, choose, lambda _: None)
        return watcher.measure(start, horizons, hyper["window"], result)

    def compare(game: DecisionGame, path: Path, turn: int, rng: np.random.Generator) -> tuple[list[dict], int]:
        """Confronti che partono da un salvataggio, e quanti ne sono saltati."""
        trials: list[dict] = []
        skipped = 0
        horizons = reach(hyper["horizons"], hyper["long_share"], rng)
        try:
            steps = reference_turn(game, path, turn)
            if not steps:
                return [], 0
            start = steps[0].turn
            until = turn + int(np.ceil((max(horizons) + 1) * turn / max(start, 1)))
            baseline = follow(game, path, until, start, steps, 0, steps[0].action, horizons)
        except (EngineError, Diverged):
            game.close()
            return [], 1
        if baseline is None:
            return [], 1
        for position in pick(steps, domain_of, hyper["trials_per_turn"], rng):
            step = steps[position]
            other = alternative(step, hyper["plausible"], rng)
            try:
                changed = follow(game, path, until, start, steps, position, other, horizons)
            except (EngineError, Diverged):  # la JVM è rimasta in attesa di una risposta: va chiusa
                game.close()
                changed = None
            if changed is None:
                skipped += 1
                continue
            before = [(s.kind, s.options[s.action]) for s in steps[max(0, position - hyper["recent"]):position]]
            trials.append({"domain": domain_of[step.kind], "type": step.kind, "turn": start, "options": step.options, "action": step.action,
                           "other": other, "encoded": step.row["encoded"], "recent": before, "baseline": baseline, "changed": changed})
        return trials, skipped

    def task(game: DecisionGame, seed: int) -> dict:
        torch.manual_seed(seed)
        begun = time.time()
        parts = folder / f"{seed}.parts"
        parts.mkdir(parents=True, exist_ok=True)

        def begin() -> tuple[dict, list[int]]:
            """Gioca la partita e sceglie i salvataggi da cui partire."""
            saved: dict[int, Path] = {}

            def save(turn: int) -> Path:
                saved[turn] = parts / f"{turn}.sav"
                return saved[turn]

            _, final = game.play(cfg["difficulty"], seed, cfg["opponent"], cfg["max_turns"], types, lambda d: owner[d["type"]].choose(d, sample=True),
                                 None, 0, make_scenario(varied_settings(cfg), seed), lambda _: None, save, hyper["save_turns"])
            turns = [t for t in saved if t < final["turn"]]
            chosen = sorted(np.random.default_rng(seed).choice(turns, min(hyper["turns_per_game"], len(turns)), replace=False).tolist())
            for turn in set(saved) - set(chosen):
                saved[turn].unlink(missing_ok=True)
            return final, chosen

        final, chosen = kept(parts / "partita.pkl", begin)
        played = time.time()
        trials: list[dict] = []
        skipped = 0
        for turn in chosen:
            # un caso diverso per ogni salvataggio, uguale anche se la raccolta riprende da qui
            made, lost = kept(parts / f"{turn}.pkl", lambda: compare(game, parts / f"{turn}.sav", turn, np.random.default_rng([seed, turn])))
            trials += made
            skipped += lost
        views: list = []
        return {"game": (pack(detach_views(trials, views)), views, final, skipped), "made": len(trials), "seconds": (round(played - begun), round(time.time() - played))}

    return task


def record(config: dict, policies: list[DecisionPolicy], count: int, folder: Path) -> None:
    """Fa i confronti delle partite che mancano, un file per partita in `folder`; interrotta e rilanciata, riprende anche le partite a metà (`<seme>.parts`)."""
    folder.mkdir(parents=True, exist_ok=True)
    start = config["decision"]["trials"]["seeds_start"]
    missing = [seed for seed in range(start, start + count) if not (folder / f"{seed}.pkl").exists()]
    print(f"{count - len(missing)} partite già fatte, {len(missing)} da fare", flush=True)
    if missing:
        for n, (seed, r) in enumerate(run_games_apart(config, missing, trial_player, pickle.dumps((policies, folder.resolve())), config["decision"]["workers"]), 1):
            write(folder / f"{seed}.pkl", r["game"])
            shutil.rmtree(folder / f"{seed}.parts", ignore_errors=True)
            print(f"{n}/{len(missing)} partita {seed}: {r['made']} confronti, {r['game'][3]} saltati; secondi (partita, confronti) {r['seconds']}", flush=True)


def main(arguments: Optional[Sequence[str]] = None) -> None:
    """Raccoglie i confronti."""
    parser = argparse.ArgumentParser(description="Confronti tra scelte per la rete madre")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--agent", required=True, help="reti che giocano, separate da virgola")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--out", default="madre", help="i file vanno in <data_dir>/trials_<out>")
    args = parser.parse_args(arguments)
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    policies = [DecisionPolicy.load(Path(path)) for path in args.agent.split(",")]
    record(config, policies, args.games, Path(config["decision"]["data_dir"]) / f"trials_{args.out}")


if __name__ == "__main__":
    main()
