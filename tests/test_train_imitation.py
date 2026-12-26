"""Test della preparazione dei dati per l'imitazione."""

import numpy as np

from train_imitation import prepare


class _Encoder:
    """Codificatore minimo: lo stato è il numero della decisione."""

    def encode(self, decision: dict) -> tuple:
        """Restituisce (stato, indici, caratteristiche)."""
        return np.array([decision["n"]], dtype=np.float32), np.array([0, 1]), np.zeros((2, 1), dtype=np.float32)


def _game() -> dict:
    decisions = [{"n": n, "options": [["a"], ["b"]], "teacher": 0, "type": "unit"} for n in range(50)]
    return {"seed": 3, "decisions": [*decisions, {"n": 99, "options": [["a"]], "teacher": 0, "type": "unit"}], "result": {"won": True}}


def test_prepare_drops_forced_choices() -> None:
    """Le decisioni con una sola opzione non insegnano nulla."""
    assert [r[0][0][0] for r in prepare([_game()], _Encoder())[0]] == list(range(50))


def test_prepare_samples_long_games() -> None:
    """Con un limite resta un campione senza doppioni, sempre lo stesso per lo stesso seed."""
    first, again = ([r[0][0][0] for r in prepare([_game()], _Encoder(), 10)[0]] for _ in range(2))
    assert len(set(first)) == 10 and first == again
