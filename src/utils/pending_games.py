"""Partite del ciclo di RL in corso, salvate su disco: un'interruzione perde solo quelle non finite."""

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Iterable

import torch


def fingerprint(policies: Iterable[torch.nn.Module]) -> str:
    """Impronta dei pesi: le partite valgono solo per le reti che le hanno giocate."""
    digest = hashlib.sha256()
    for policy in policies:
        for name, value in policy.state_dict().items():
            digest.update(name.encode())
            digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


class PendingGames:
    """Una cartella con l'elenco dei seed del ciclo e un file per ogni partita finita."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._plan = folder / "ciclo.json"

    def begin(self, key: str, seeds: list[int]) -> tuple[list[int], dict[int, tuple]]:
        """
        Apre un ciclo giocato dalle reti con impronta `key`.

        Returns:
            (seed del ciclo, partite già finite); se c'era un ciclo interrotto delle stesse reti sono i suoi, altrimenti `seeds` e nessuna.
        """
        self._folder.mkdir(parents=True, exist_ok=True)
        if self._plan.exists():
            plan = json.loads(self._plan.read_text(encoding="utf-8"))
            if plan["key"] == key:
                return plan["seeds"], {int(p.stem): pickle.loads(p.read_bytes()) for p in self._folder.glob("*.pkl")}
        self.clear()
        self._write(self._plan, json.dumps({"key": key, "seeds": seeds}).encode())
        return seeds, {}

    def add(self, seed: int, game: tuple) -> None:
        """Salva una partita finita."""
        self._write(self._folder / f"{seed}.pkl", pickle.dumps(game, protocol=pickle.HIGHEST_PROTOCOL))

    def clear(self) -> None:
        """Dimentica il ciclo: le sue partite sono state usate o non valgono più."""
        self._plan.unlink(missing_ok=True)
        for path in self._folder.glob("*.pkl"):
            path.unlink()

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        partial = path.with_suffix(".tmp")  # mai un file a metà col nome definitivo
        partial.write_bytes(data)
        os.replace(partial, path)
