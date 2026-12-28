"""Scenari di partita: civiltà, avversari, tipo e dimensione della mappa, ricavati dal seed."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Scenario:
    """Una partita da giocare; i nomi sono quelli del motore."""

    nation: str
    opponents: tuple[str, ...]
    map_type: str
    map_size: str
    city_states: Optional[int] = None  # None = partita senza città-stato, barbari e spie
    speed: Optional[str] = None  # None = velocità predefinita del motore, senza vittoria a tempo
    mod: Optional[str] = None  # richiede `speed`
    max_turns: Optional[int] = None  # durata alla velocità `speed`; None = quella generale del config

    @property
    def arguments(self) -> tuple[str, str]:
        """(avversari, "nazione tipo dimensione[/velocità[/mod]] [città-stato]") nel formato del protocollo: "_" al posto degli spazi."""
        def token(name: str) -> str:
            return name.replace(" ", "_")
        minor = "" if self.city_states is None else f" {self.city_states}"
        speed = f"/{token(self.speed)}" if self.speed else ""
        speed += f"/{token(self.mod)}" if self.mod else ""
        return ",".join(token(o) for o in self.opponents), f"{token(self.nation)} {token(self.map_type)} {token(self.map_size)}{speed}{minor}"


def _nation_weights(base: int, added: int) -> np.ndarray:
    """Metà delle estrazioni alle civiltà di base e metà a quelle della mod, qualunque sia il loro numero."""
    return np.array([0.5 / base] * base + [0.5 / added] * added)


def varied_settings(decision: dict) -> dict:
    """Impostazioni delle partite varie: `decision.scenarios` più, se c'è, la mod di `decision.mod`."""
    return {**decision["scenarios"], "mod": decision.get("mod")}


def make_scenario(settings: dict, seed: int) -> Scenario:
    """
    Scenario del seed: lo stesso seed dà sempre lo stesso scenario, così agenti diversi si confrontano a parità di partita.

    Args:
        settings: sezione `decision.scenarios` del config, o `varied_settings` per giocare anche con la mod.
    """
    rng = np.random.default_rng([seed, settings["salt"]])
    sizes = settings["sizes"]
    names = list(sizes)
    weights = np.array([sizes[name]["weight"] for name in names], dtype=float)
    size = names[rng.choice(len(names), p=weights / weights.sum())]
    count = int(rng.integers(sizes[size]["opponents"][0], sizes[size]["opponents"][1] + 1))
    nations = rng.choice(settings["nations"], size=count + 1, replace=False).tolist()
    map_type = str(rng.choice(settings["map_types"]))
    speed, max_turns = None, None
    if speeds := settings.get("speeds"):  # estratta per ultima: il resto dello scenario non dipende dalle velocità
        weights = np.array([value["weight"] for value in speeds.values()], dtype=float)
        speed = list(speeds)[rng.choice(len(speeds), p=weights / weights.sum())]
        max_turns = speeds[speed]["max_turns"]
    mod = settings.get("mod")
    if mod and rng.random() < mod["share"]:  # nelle partite con la mod giocano anche le sue civiltà
        nations = rng.choice([*settings["nations"], *mod["nations"]], size=count + 1, replace=False,
                             p=_nation_weights(len(settings["nations"]), len(mod["nations"]))).tolist()
    else:
        mod = None
    return Scenario(nations[0], tuple(nations[1:]), map_type, size,
                    sizes[size]["city_states"] if settings["minor_powers"] else None, speed, mod and mod["name"], max_turns)
