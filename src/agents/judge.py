"""
Giudice dei confronti: probabilità di vittoria stimata solo dalla situazione vera (classifiche di Unciv), imparata dagli esiti.

Le reti che giocano vedono anche le politiche e le altre scelte già fatte, e davanti a una scelta mai provata sbagliano la stima:
con la politica Onore davano +8 punti dopo 5 turni, a parità di tutto, ma le partite intere vinte crollavano (vedi 33_rete_madre.md).
"""

from typing import Optional, Sequence

import numpy as np
import torch

_HAPPINESS = 7  # posizione della felicità nelle classifiche: l'unica che può essere negativa


def _ranking(values: Sequence[float]) -> np.ndarray:
    """Classifiche in scala logaritmica, tranne la felicità."""
    array = np.asarray(values, dtype=np.float64)
    result = np.log1p(np.maximum(array, 0))
    result[_HAPPINESS] = array[_HAPPINESS] / 20
    return result


def standing(turn: float, measure: dict) -> np.ndarray:
    """Situazione misurata al turno Quick `turn`: classifiche, distacco dal rivale più forte (zero se sconosciuto), città; anche moltiplicate per il tempo."""
    me, known, time = _ranking(measure["me"]), measure["opp"] is not None, turn / 100
    lead = me - _ranking(measure["opp"]) if known else np.zeros_like(me)
    return np.concatenate([me, lead, me * time, lead * time,
                           [time, time * time, known, known * time, measure["cities"], measure["cities"] * time]])


class Judge:
    """Regressione logistica sulla situazione vera."""

    def __init__(self, center: np.ndarray, spread: np.ndarray, weights: np.ndarray) -> None:
        self._center, self._spread, self._weights = center, spread, weights

    @classmethod
    def fit(cls, situations: np.ndarray, won: np.ndarray, games: np.ndarray, ridge: float) -> "Judge":
        """
        Impara dagli esiti; ogni partita pesa uguale, qualunque sia il numero delle sue situazioni.

        Args:
            situations: (n, caratteristiche) da `standing`.
            won: esito della partita di ogni situazione.
            games: numero della partita di ogni situazione.
            ridge: freno ai pesi grandi.
        """
        center, spread = situations.mean(0), situations.std(0) + 1e-6
        inputs = torch.tensor((situations - center) / spread)
        target = torch.tensor(np.asarray(won, dtype=np.float64))
        _, index, counts = np.unique(games, return_inverse=True, return_counts=True)
        share = torch.tensor(1 / counts[index] / len(counts))
        weights = torch.zeros(inputs.shape[1] + 1, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([weights], max_iter=200, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            errors = torch.nn.functional.binary_cross_entropy_with_logits(inputs @ weights[1:] + weights[0], target, reduction="none")
            loss = (share * errors).sum() + ridge * (weights[1:] ** 2).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        return cls(center, spread, weights.detach().numpy())

    def chance(self, turn: float, measure: dict) -> float:
        """Probabilità di vittoria di una situazione di record_trials.py; l'esito se la partita è finita."""
        if measure["ended"]:
            return float(measure["won"])
        score = (standing(turn, measure) - self._center) / self._spread @ self._weights[1:] + self._weights[0]
        return float(1 / (1 + np.exp(-score)))

    def gain(self, turn: float, baseline: dict, changed: dict) -> float:
        """Quanto l'alternativa ha cambiato la probabilità di vittoria."""
        return self.chance(turn, changed) - self.chance(turn, baseline)


def judges(points: Sequence[tuple[int, float, dict]], won: Sequence[bool], folds: int, ridge: float,
           rng: Optional[np.random.Generator] = None) -> list[Judge]:
    """
    Un giudice per ogni partita, addestrato senza il gruppo a cui quella partita appartiene: non può conoscerne l'esito.

    Args:
        points: (partita, turno, situazione) non ancora finite.
        won: esito di ogni partita.
        folds: gruppi di partite.
        rng: divide le partite in gruppi.
    """
    group = (rng or np.random.default_rng(0)).permutation(len(won)) % folds
    games = np.array([game for game, _, _ in points])
    situations = np.stack([standing(turn, measure) for _, turn, measure in points])
    outcomes = np.asarray(won, dtype=np.float64)[games]
    fitted = [Judge.fit(situations[group[games] != fold], outcomes[group[games] != fold], games[group[games] != fold], ridge)
              for fold in range(folds)]
    return [fitted[number] for number in group]
