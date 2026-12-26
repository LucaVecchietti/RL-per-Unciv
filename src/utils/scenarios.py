"""Scenari di partita: civiltà, avversari, tipo e dimensione della mappa, ricavati dal seed."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scenario:
    """Una partita da giocare; i nomi sono quelli del motore."""

    nation: str
    opponents: tuple[str, ...]
    map_type: str
    map_size: str

    @property
    def arguments(self) -> tuple[str, str]:
        """(avversari, "nazione tipo dimensione") nel formato del protocollo: "_" al posto degli spazi."""
        def token(name: str) -> str:
            return name.replace(" ", "_")
        return ",".join(token(o) for o in self.opponents), f"{token(self.nation)} {token(self.map_type)} {token(self.map_size)}"


def make_scenario(settings: dict, seed: int) -> Scenario:
    """
    Scenario del seed: lo stesso seed dà sempre lo stesso scenario, così agenti diversi si confrontano a parità di partita.

    Args:
        settings: sezione `decision.scenarios` del config.
    """
    rng = np.random.default_rng([seed, settings["salt"]])
    sizes = settings["sizes"]
    names = list(sizes)
    weights = np.array([sizes[name]["weight"] for name in names], dtype=float)
    size = names[rng.choice(len(names), p=weights / weights.sum())]
    count = int(rng.integers(sizes[size]["opponents"][0], sizes[size]["opponents"][1] + 1))
    nations = rng.choice(settings["nations"], size=count + 1, replace=False).tolist()
    return Scenario(nations[0], tuple(nations[1:]), str(rng.choice(settings["map_types"])), size)
