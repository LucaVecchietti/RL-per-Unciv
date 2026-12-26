"""Scrittura di file che altri programmi possono leggere nello stesso momento."""

import time
from pathlib import Path


def write_atomic(path: Path, text: str, attempts: int = 50, wait: float = 0.1) -> None:
    """
    Sostituisce `path` in un colpo solo, così chi legge non vede mai un file a metà.

    Su Windows la sostituzione fallisce se in quell'istante un altro programma (la dashboard) tiene aperto il file:
    si riprova per `attempts` volte, a distanza di `wait` secondi, poi l'errore viene propagato.
    """
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    for attempt in range(1, attempts + 1):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(wait)
