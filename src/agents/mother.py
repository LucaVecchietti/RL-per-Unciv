"""La rete madre: un voto a ogni opzione di ogni decisione, qualunque rete l'abbia presa."""

from pathlib import Path
from typing import NamedTuple, Sequence

import torch
from torch import nn

from src.agents.decision_policy import DecisionPolicy, Encoded, collate


class Question(NamedTuple):
    """Decisioni viste dalla madre, tutte dello stesso ambito."""

    domain: torch.Tensor    # (n,) numero dell'ambito
    situation: torch.Tensor # (n, caratteristiche)
    options: torch.Tensor   # (n, opzioni, caratteristiche)
    recent: torch.Tensor    # (n, precedenti) numero di ogni decisione già presa nel turno, 0 = nessuna


class Mother(nn.Module):
    """
    Una sola rete per tutti gli ambiti. Parte da ciò che le reti che giocano hanno già capito della situazione e delle opzioni
    (`DecisionPolicy.features`) e aggiunge le decisioni già prese nel turno da tutte.

    Per ogni scalino di `horizons` (turni dopo la scelta) prevede quanto cambia la probabilità di vittoria; il voto è la media degli scalini,
    ciascuno misurato sulla propria ampiezza tipica (`scale`), così quelli lontani e rumorosi non coprono gli altri.
    Contano le differenze tra opzioni, non il valore in sé.
    """

    def __init__(self, domains: Sequence[str], names: Sequence[str], width: int, hidden: int, embedding: int, dropout: float = 0.0,
                 horizons: Sequence[int] = (30,)) -> None:
        """`names`: decisioni riconoscibili tra le precedenti, come `label`; `width`: numeri di `DecisionPolicy.features`."""
        super().__init__()
        self.sizes = {"width": width, "hidden": hidden, "embedding": embedding, "dropout": dropout, "horizons": list(horizons)}
        self.domains, self.names = list(domains), list(names)
        self._index = {name: i for i, name in enumerate(names, 1)}
        self.domain = nn.Embedding(len(self.domains), embedding)
        self.recent = nn.Embedding(len(self.names) + 1, embedding, padding_idx=0)
        # le reti hanno imparato ciascuna un proprio linguaggio: un ingresso per ambito, poi tutto in comune
        self.situation = nn.ModuleList(nn.Linear(width, hidden) for _ in self.domains)
        self.option = nn.ModuleList(nn.Linear(width, hidden) for _ in self.domains)
        self.body = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * hidden + 2 * embedding, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, len(horizons)))
        self.register_buffer("scale", torch.ones(len(horizons)))

    @staticmethod
    def label(kind: str, option: str) -> str:
        """Nome di una decisione presa."""
        return f"{kind}:{option}"

    def remember(self, taken: Sequence[tuple[str, str]], length: int) -> torch.Tensor:
        """Numeri delle ultime `length` decisioni (tipo, opzione scelta); quelle sconosciute contano come nessuna."""
        numbers = [self._index.get(self.label(*t), 0) for t in taken[-length:]]
        return torch.tensor(numbers + [0] * (length - len(numbers)))

    def forward(self, question: Question) -> torch.Tensor:
        """Voto di ogni opzione."""
        return self.foresee(question).mean(-1)

    def foresee(self, question: Question) -> torch.Tensor:
        """(n, opzioni, scalini): previsione a ogni scalino, in ampiezze tipiche; per `scale` diventa in centesimi di probabilità."""
        number = int(question.domain[0])
        width = question.options.shape[1]
        known = (question.recent > 0).unsqueeze(-1)
        recent = (self.recent(question.recent) * known).sum(1) / known.sum(1).clamp(min=1)
        shared = torch.cat([self.situation[number](question.situation), self.domain(question.domain), recent], dim=1)
        return self.body(torch.cat([shared.unsqueeze(1).expand(-1, width, -1), self.option[number](question.options)], dim=-1))

    @torch.no_grad()
    def ask(self, policy: DecisionPolicy, encoded: Sequence[Encoded], recent: torch.Tensor) -> Question:
        """Prepara la domanda per decisioni codificate da `policy`."""
        states, ids, features, _, *looks = collate(encoded)
        situation, options = policy.features(states, ids, features, *looks)
        return Question(torch.full((len(encoded),), self.domains.index(policy.encoder.domain)), situation, torch.relu(options), recent)

    def save(self, path: Path) -> None:
        """Salva pesi, dimensioni ed elenchi."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"weights": self.state_dict(), "sizes": self.sizes, "domains": self.domains, "names": self.names}, path)

    @classmethod
    def load(cls, path: Path) -> "Mother":
        """Ricarica una rete salvata con `save`."""
        data = torch.load(path, weights_only=True)
        mother = cls(data["domains"], data["names"], **data["sizes"])
        mother.load_state_dict(data["weights"])
        return mother.eval()
