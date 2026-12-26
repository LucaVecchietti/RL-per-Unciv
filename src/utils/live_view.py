"""Pubblica su file le partite dell'agente completo, per la mappa dal vivo della dashboard."""

import json
import os
import time
from pathlib import Path
from typing import Optional

# ordine di RankingType nel motore
_STATS = ("score", "population", "growth", "production", "gold", "territory", "force", "happiness", "techs", "culture")
_RECENT_DECISIONS = 12


class LiveView:
    """
    Segue una partita alla volta e ne scrive lo stato in `game_<tag>.json`.

    Un errore di scrittura non ferma mai la partita: la dashboard può avere il file aperto.
    """

    def __init__(self, folder: Path, tag: str, role: str, min_interval: float, delay: float = 0.0) -> None:
        """`min_interval`: secondi minimi tra due scritture; `delay`: pausa a ogni istantanea, per guardare."""
        self._target = folder / f"game_{tag}.json"
        self._base = {"tag": tag, "role": role}
        self._min_interval = min_interval
        self._delay = delay
        self._state: dict = {}
        self._written = 0.0
        folder.mkdir(parents=True, exist_ok=True)

    def start(self, seed: int, difficulty: str, opponent: str, max_turns: int, nation: str = "India",
              world: str = "") -> None:
        """Nuova partita; `world`: tipo e dimensione della mappa, se diversi dal duello di riferimento."""
        self._state = {**self._base, "map_seed": seed, "difficulty": difficulty, "opponent": opponent, "nation": nation, "world": world,
                       "max_turns": max_turns, "turn": 0, "war": False, "outcome": None, "strategy": None,
                       "history": [], "decisions": []}

    def decision(self, decision: dict, action: int) -> None:
        """Registra una scelta dell'agente (mostrata alla prossima istantanea)."""
        name, taught = decision["options"][action][0], decision["teacher"]
        preferred = decision["options"][taught][0] if taught >= 0 else name  # -1: il maestro non si è espresso
        if "city" in decision:
            name, preferred = (f"{decision['city']['name']}: {n}" for n in (name, preferred))
        recent = self._state["decisions"]
        recent.append({"turn": decision["turn"], "type": decision["type"], "choice": name, "teacher": preferred})
        del recent[:-_RECENT_DECISIONS]

    def snapshot(self, data: dict) -> None:
        """Riceve un'istantanea del motore."""
        me, opp = ({**dict(zip(_STATS, data[side])), "cities": count}
                   for side, count in zip(("me", "opp"), data["cities"]))
        self._state.update(turn=data["turn"], war=data["war"], me=me, opp=opp, map=data["map"])
        history = self._state["history"]
        if not history or history[-1]["turn"] < data["turn"]:
            history.append({"turn": data["turn"], "me": me, "opp": opp})
        if time.time() - self._written >= self._min_interval:
            self._write()
        if self._delay:
            time.sleep(self._delay)

    def finish(self, result: dict) -> None:
        """Pubblica l'esito."""
        if result["winner"]:
            self._state["outcome"] = "win" if result["won"] else "loss"
        else:
            self._state["outcome"] = "ahead" if result["me"][0] > result["opp"][0] else "behind"
        if "me" in self._state:
            self._write()

    def _write(self) -> None:
        self._written = time.time()
        temporary = self._target.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps({**self._state, "updated": self._written}), encoding="utf-8")
            os.replace(temporary, self._target)
        except OSError:
            pass


def make_live_view(config: dict, slot: int, role: str, delay: Optional[float] = None) -> LiveView:
    """LiveView per la JVM numero `slot`, con i parametri di `decision.live`."""
    live = config["decision"]["live"]
    return LiveView(Path(live["dir"]), f"{role}_{slot}", role, 0.0 if delay else live["min_interval"], delay or 0.0)
