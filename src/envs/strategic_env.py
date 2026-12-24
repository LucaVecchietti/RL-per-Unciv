"""Ambiente strategico: l'agente sceglie una strategia ogni N turni, il motore Unciv la esegue."""

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import yaml

from src.utils.headless import UncivHeadless

PLAYER = "India"
# Statistiche in statsHistory (RankingType del motore): lettera → nome
_STATS = {
    "S": "score", "N": "population", "C": "growth", "P": "production", "G": "gold",
    "T": "territory", "F": "force", "W": "techs", "A": "culture", "H": "happiness",
}
_SHARE_STATS = [s for s in _STATS.values() if s != "happiness"]
_STAT_RE = re.compile(r"([A-Z])(-?\d+)")
_N_FIXED = len(_SHARE_STATS) + 11


def read_civ(raw: dict, name: str) -> dict:
    """Estrae dal save le statistiche correnti di una civiltà (zeri se non ancora disponibili)."""
    civ = next(c for c in raw["civilizations"] if c.get("civName") == name)
    result: dict = {stat: 0 for stat in _STATS.values()}
    history = civ.get("statsHistory") or {}
    if history:
        latest = history[max(history, key=int)]
        for letter, value in _STAT_RE.findall(latest):
            if letter in _STATS:
                result[_STATS[letter]] = int(value)
    cities = civ.get("cities") or []
    result["cities"] = len(cities)
    if civ.get("citiesCreated") and not cities:
        # civ eliminata: la storia si ferma all'ultimo turno in vita
        result.update({stat: 0 for stat in _STATS.values()})
    result["eliminated"] = bool(civ.get("citiesCreated")) and not cities
    return result


def read_map(raw: dict, opponent: str) -> dict:
    """
    Riduce la mappa del save al necessario per disegnarla. Proprietari: 0 nessuno, 1 noi, 2 rivale.

    Returns:
        tiles: [x, y, terreno, proprietario, unità militare, suo proprietario, unità civile, suo proprietario]
        cities: [x, y, nome, popolazione, proprietario, capitale]
    """
    side = {PLAYER: 1, opponent: 2}
    owners: dict[tuple[int, int], int] = {}
    cities = []
    for civ in raw["civilizations"]:
        owner = side.get(civ.get("civName"), 0)
        for city in civ.get("cities") or []:
            for pos in city.get("tiles") or []:
                owners[(pos.get("x", 0), pos.get("y", 0))] = owner
            pos = city.get("location") or {}
            cities.append([pos.get("x", 0), pos.get("y", 0), city.get("name", ""),
                           (city.get("population") or {}).get("population", 1), owner,
                           bool(city.get("isOriginalCapital"))])
    tiles = []
    for tile in raw.get("tileMap", {}).get("tileList", []):
        pos = tile.get("position") or {}
        x, y = pos.get("x", 0), pos.get("y", 0)
        features = tile.get("terrainFeatures") or []
        terrain = next((f for f in ("Forest", "Jungle", "Hill") if f in features), tile.get("baseTerrain", ""))
        military, civilian = tile.get("militaryUnit") or {}, tile.get("civilianUnit") or {}
        tiles.append([x, y, terrain, owners.get((x, y), 0),
                      military.get("name", ""), side.get(military.get("owner"), 0),
                      civilian.get("name", ""), side.get(civilian.get("owner"), 0)])
    return {"tiles": tiles, "cities": cities}


def share(mine: float, theirs: float) -> float:
    """Quota [0,1] di una statistica rispetto al rivale; 0.5 se entrambe nulle."""
    mine, theirs = max(0.0, float(mine)), max(0.0, float(theirs))
    return mine / (mine + theirs) if mine + theirs > 0 else 0.5


class StrategicEnv(gym.Env):
    """
    Duello India (agente) vs AI Unciv.

    Azione: Discrete(n strategie). Ogni step gioca `decision_turns` turni.
    Osservazione: quote rispetto al rivale, valori assoluti, tempo, guerra e strategia precedente.
    Esito: "win"/"loss" per vittoria o eliminazione; a fine turni decide il punteggio
    ("ahead"/"behind"), riportato separatamente dalle vittorie vere.
    """

    metadata = {"render_modes": []}

    def __init__(self, config_path: str = "config/default_config.yaml", env_rank: int = 0,
                 role: str = "train", watch_delay: Optional[float] = None) -> None:
        """`watch_delay`: se impostato gioca un turno alla volta con questa pausa (s), per guardare la partita."""
        super().__init__()
        self.watch_delay = watch_delay
        self._map: dict = {"tiles": [], "cities": []}
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        self.cfg: dict = config["strategic"]
        unciv_cfg = config.get("unciv", {})
        self.role = role
        self.tag = f"{role}_{env_rank}"
        self.save_path = Path(config["paths"]["unciv_saves"]) / f"current_game_strategic_{self.tag}.json"
        self.live_dir = Path(self.cfg["live_dir"])
        self.live_dir.mkdir(parents=True, exist_ok=True)
        self.strategy_names: list[str] = list(self.cfg["strategies"])
        self.headless = UncivHeadless(
            jar_path=self.cfg["jar_path"],
            timeout=unciv_cfg.get("headless_timeout", 60),
            java_path=unciv_cfg.get("java_path", "java"),
            java_options=unciv_cfg.get("java_options"),
        )
        self.action_space = gym.spaces.Discrete(len(self.strategy_names))
        self.observation_space = gym.spaces.Box(
            -1.0, 1.0, shape=(_N_FIXED + len(self.strategy_names),), dtype=np.float32
        )
        self._seed_map = 0
        self._turn = 0
        self._me: dict = {}
        self._opp: dict = {}
        self._war = False
        self._victory: Optional[dict] = None
        self._last_action: Optional[int] = None
        self._last_share = 0.5
        self._trend = 0.0
        self._history: list[dict] = []

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> tuple[np.ndarray, dict]:
        """Nuova partita. `options={"map_seed": n}` fissa la mappa (valutazione)."""
        super().reset(seed=seed)
        fixed = (options or {}).get("map_seed")
        low, high = self.cfg["train_seeds"]
        for attempt in range(5):
            self._seed_map = int(fixed) if fixed is not None else int(self.np_random.integers(low, high + 1))
            try:
                self.headless.new_duel(self.save_path, self.cfg["difficulty"], self._seed_map, self.cfg["opponent"])
                break
            except RuntimeError:
                # alcune mappe non sono generabili: in training se ne prova un'altra
                if fixed is not None or attempt == 4:
                    raise
        self._last_action, self._trend, self._history = None, 0.0, []
        self._read_state()
        self._last_share = share(self._me["score"], self._opp["score"])
        self._write_live(None)
        return self._obs(), {"map_seed": self._seed_map}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Applica la strategia per `decision_turns` turni e calcola la reward."""
        action = int(action)
        name = self.strategy_names[action]
        turns = min(self.cfg["decision_turns"], self.cfg["max_turns"] - self._turn)
        self._play(turns, name)
        current = share(self._me["score"], self._opp["score"])
        self._trend, self._last_share = current - self._last_share, current
        self._last_action = action
        self._history.append({"turn": self._turn, "strategy": name, "war": self._war,
                              "me": dict(self._me), "opp": dict(self._opp)})
        weights = self.cfg["reward"]
        reward = weights["score_share"] * self._trend
        outcome = self._outcome()
        if outcome == "win":
            reward += weights["win"]
        elif outcome == "loss":
            reward += weights["loss"]
        done = outcome is not None
        info: dict = {"turn": self._turn, "map_seed": self._seed_map, "score_share": current}
        if done:
            info["outcome"] = outcome
            info["techs"], info["population"] = self._me["techs"], self._me["population"]
            info["strategies"] = [h["strategy"] for h in self._history]
        self._write_live(outcome)
        # Il limite di turni è la fine della partita (il tempo è nell'osservazione): sempre terminated.
        return self._obs(), float(reward), done, False, info

    def close(self) -> None:
        """Spegne la JVM."""
        self.headless.close()

    def _play(self, turns: int, name: str) -> None:
        """Gioca i turni in blocco, oppure uno alla volta se la partita viene guardata."""
        strategy = self.cfg["strategies"][name]
        if self.watch_delay is None:
            self.headless.auto_turns(self.save_path, turns, strategy)
            self._read_state()
            return
        for _ in range(turns):
            self.headless.auto_turns(self.save_path, 1, strategy)
            self._read_state()
            self._write_live(None, name)
            if self._me["eliminated"] or self._opp["eliminated"] or self._victory:
                return
            time.sleep(self.watch_delay)

    def _read_state(self) -> None:
        with open(self.save_path, encoding="utf-8") as f:
            raw = json.load(f)
        opponent = self.cfg["opponent"]
        self._turn = int(raw.get("turns", 0))
        self._me, self._opp = read_civ(raw, PLAYER), read_civ(raw, opponent)
        self._victory = raw.get("victoryData")
        self._map = read_map(raw, opponent)
        civ = next(c for c in raw["civilizations"] if c.get("civName") == PLAYER)
        relation = (civ.get("diplomacy") or {}).get(opponent)
        # il motore omette i valori di default: relazione senza status = guerra
        self._war = relation is not None and relation.get("diplomaticStatus", "War") == "War"

    def _outcome(self) -> Optional[str]:
        if self._me["eliminated"]:
            return "loss"
        if self._opp["eliminated"]:
            return "win"
        if self._victory:
            return "win" if self._victory.get("winningCiv") == PLAYER else "loss"
        if self._turn >= self.cfg["max_turns"]:
            return "ahead" if self._last_share > 0.5 else "behind"
        return None

    def _obs(self) -> np.ndarray:
        me, opp = self._me, self._opp
        values = [share(me[s], opp[s]) for s in _SHARE_STATS]
        values += [
            share(me["cities"], opp["cities"]),
            self._turn / self.cfg["max_turns"],
            me["population"] / 200, me["techs"] / 80, me["cities"] / 12,
            math.tanh(me["gold"] / 1000), math.tanh(me["happiness"] / 20), math.tanh(opp["happiness"] / 20),
            math.log1p(max(0, me["force"])) / 12,
            float(self._war),
            math.tanh(self._trend * 10),
        ]
        values += [float(self._last_action == i) for i in range(len(self.strategy_names))]
        return np.clip(np.array(values, dtype=np.float32), -1.0, 1.0)

    def _write_live(self, outcome: Optional[str], strategy: Optional[str] = None) -> None:
        """Pubblica lo stato per la dashboard; un errore qui non deve mai fermare il training."""
        state = {"tag": self.tag, "role": self.role, "updated": time.time(), "map_seed": self._seed_map,
                 "difficulty": self.cfg["difficulty"], "opponent": self.cfg["opponent"],
                 "max_turns": self.cfg["max_turns"], "turn": self._turn, "outcome": outcome, "war": self._war,
                 "me": self._me, "opp": self._opp, "history": self._history, "map": self._map,
                 "strategy": strategy or (self._history[-1]["strategy"] if self._history else None)}
        try:
            target = self.live_dir / f"game_{self.tag}.json"
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            os.replace(tmp, target)
            if outcome is not None:
                row = {"time": time.time(), "role": self.role, "tag": self.tag, "map_seed": self._seed_map,
                       "outcome": outcome, "turn": self._turn, "share": round(self._last_share, 4),
                       "strategies": [h["strategy"] for h in self._history]}
                with open(self.live_dir / f"results_{self.tag}.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
        except OSError:
            pass  # file letto dalla dashboard in quell'istante (Windows): aggiornamento al prossimo step
