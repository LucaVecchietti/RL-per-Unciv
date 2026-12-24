"""Rete che assegna un punteggio a ogni opzione legale di una decisione, più una stima di vittoria."""

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

DECISION_TYPES = ("tech", "freetech", "policy")
RANKING_SIZE = 10
SCALARS = 6 + 2 * RANKING_SIZE + 6 + 3 + len(DECISION_TYPES)
OPTION_FEATURES = 2


def _squash(values: Sequence[float]) -> np.ndarray:
    """Comprime grandezze di scala molto diversa mantenendo il segno."""
    array = np.asarray(values, dtype=np.float32)
    return np.sign(array) * np.log1p(np.abs(array)) / 5.0


class DecisionEncoder:
    """Converte una decisione del motore in array numerici."""

    def __init__(self, vocabulary: dict) -> None:
        self.vocabulary = vocabulary
        entries = vocabulary["techs"] + vocabulary["policies"]
        self.index = {name: i for i, (name, _) in enumerate(entries)}
        self.level = np.array([level for _, level in entries], dtype=np.float32) / 10.0

    @property
    def state_size(self) -> int:
        """Dimensione del vettore di stato."""
        return SCALARS + len(self.index)

    def encode(self, decision: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Restituisce (stato, indici delle opzioni, caratteristiche delle opzioni)."""
        kind = [float(decision["type"] == name) for name in DECISION_TYPES]
        if not any(kind):
            raise ValueError(f"tipo di decisione sconosciuto: {decision['type']}")
        head = [decision["turn"] / 500, decision["era"] / 8, decision["cities"] / 10,
                float(decision["war"]), float(decision["known"]), 1.0]
        owned = np.zeros(len(self.index), dtype=np.float32)
        owned[[self.index[n] for n in decision["techs"] + decision["policies"] if n in self.index]] = 1.0
        state = np.concatenate([
            np.asarray(head, dtype=np.float32), _squash(decision["me"]),
            _squash(decision["opp"] or [0] * RANKING_SIZE), _squash(decision["income"]),
            _squash(decision["culture"]), np.asarray(kind, dtype=np.float32), owned])
        ids = np.array([self.index[name] for name, _ in decision["options"]], dtype=np.int64)
        costs = _squash([cost for _, cost in decision["options"]])
        return state, ids, np.stack([costs, self.level[ids]], axis=1)


def collate(encoded: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[torch.Tensor, ...]:
    """Unisce decisioni con numero diverso di opzioni: (stati, indici, caratteristiche, maschera)."""
    width = max(len(ids) for _, ids, _ in encoded)
    states = torch.from_numpy(np.stack([state for state, _, _ in encoded]))
    ids = torch.zeros(len(encoded), width, dtype=torch.long)
    features = torch.zeros(len(encoded), width, OPTION_FEATURES)
    mask = torch.zeros(len(encoded), width, dtype=torch.bool)
    for row, (_, option_ids, option_features) in enumerate(encoded):
        n = len(option_ids)
        ids[row, :n] = torch.from_numpy(option_ids)
        features[row, :n] = torch.from_numpy(option_features)
        mask[row, :n] = True
    return states, ids, features, mask


class DecisionPolicy(nn.Module):
    """Punteggio per opzione (le opzioni non legali non esistono) e logit di vittoria."""

    def __init__(self, encoder: DecisionEncoder, hidden: int, embedding: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.sizes = {"hidden": hidden, "embedding": embedding}
        self.trunk = nn.Sequential(nn.Linear(encoder.state_size, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.options = nn.Embedding(len(encoder.index), embedding)
        self.scorer = nn.Sequential(nn.Linear(hidden + embedding + OPTION_FEATURES, hidden), nn.ReLU(),
                                    nn.Linear(hidden, 1))
        self.value = nn.Linear(hidden, 1)

    def forward(self, states: torch.Tensor, ids: torch.Tensor, features: torch.Tensor,
                mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Restituisce (logit delle opzioni, logit di vittoria)."""
        hidden = self.trunk(states)
        wide = hidden.unsqueeze(1).expand(-1, ids.shape[1], -1)
        scores = self.scorer(torch.cat([wide, self.options(ids), features], dim=-1)).squeeze(-1)
        return scores.masked_fill(~mask, -1e9), self.value(hidden).squeeze(-1)

    @torch.no_grad()
    def choose(self, decision: dict, sample: bool = False) -> int:
        """Indice dell'opzione scelta (la migliore, oppure estratta secondo le probabilità)."""
        logits, _ = self(*collate([self.encoder.encode(decision)]))
        if sample:
            return int(torch.distributions.Categorical(logits=logits[0]).sample())
        return int(logits[0].argmax())

    def save(self, path: Path) -> None:
        """Salva pesi, dimensioni e vocabolario."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"weights": self.state_dict(), "sizes": self.sizes, "vocabulary": self.encoder.vocabulary}, path)

    @classmethod
    def load(cls, path: Path) -> "DecisionPolicy":
        """Ricarica una rete salvata con `save`."""
        data = torch.load(path, weights_only=True)
        policy = cls(DecisionEncoder(data["vocabulary"]), **data["sizes"])
        policy.load_state_dict(data["weights"])
        return policy.eval()
