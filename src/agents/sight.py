"""Vista del giocatore: mappa esplorata e rivali conosciuti (RlSight.kt), e la rete che li guarda."""

import base64
import zlib
from typing import NamedTuple, Optional, Sequence, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_DILATIONS = (1, 1, 2, 4)  # ogni casella finisce per vedere le altre entro 8


class View:
    """Ciò che si vede in un turno. La mappa resta compressa: un ciclo di RL ne conserva decine di migliaia."""

    __slots__ = ("width", "height", "rivals", "_packed", "_corner", "_full", "memo")

    def __init__(self, width: int, height: int, packed: bytes, rivals: Sequence[Sequence[float]],
                 corner: tuple[int, int] = (0, 0), full: Optional[int] = None) -> None:
        """
        Args:
            packed: livelli uno dopo l'altro, un byte per cella, compressi con zlib.
            rivals: una riga di numeri per ogni rivale conosciuto.
            corner: (riga, colonna) da cui comincia, se è un ritaglio della mappa del motore.
            full: larghezza della mappa del motore, con cui sono numerate le celle; None = `width`.
        """
        self.width, self.height, self._packed = width, height, packed
        self._corner, self._full = corner, full or width
        self.rivals = np.asarray(rivals, dtype=np.float32)  # vuoto finché non se ne conosce nessuno
        self.memo: dict[int, tuple[torch.Tensor, ...]] = {}  # rete -> ciò che ne ha capito, finché il turno è in corso

    @classmethod
    def from_engine(cls, data: dict) -> "View":
        """
        Da una riga W del motore, tenendo solo il rettangolo esplorato (primo livello).

        Le celle ignote per la rete valgono zero: toglierle non cambia nulla, e nelle mappe grandi sono la maggior parte.
        """
        whole = cls(data["width"], data["height"], base64.b64decode(data["map"]), data["rivals"])
        grid = whole.grid()
        rows, columns = grid[0].any(1).nonzero()[0], grid[0].any(0).nonzero()[0]
        if not len(rows):
            return whole
        top, left = int(rows[0]), int(columns[0])
        part = grid[:, top:rows[-1] + 1, left:columns[-1] + 1]
        return cls(part.shape[2], part.shape[1], zlib.compress(part.tobytes(), 1), whole.rivals, (top, left), whole.width)

    def grid(self) -> np.ndarray:
        """Mappa (livelli, righe, colonne), un byte per cella."""
        return np.frombuffer(zlib.decompress(self._packed), dtype=np.uint8).reshape(-1, self.height, self.width)

    def locate(self, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(righe, colonne) in `grid` delle celle numerate dal motore; -1 dove non c'è una cella o non è mai stata vista."""
        rows, columns = cells // self._full - self._corner[0], cells % self._full - self._corner[1]
        inside = (cells >= 0) & (rows >= 0) & (rows < self.height) & (columns >= 0) & (columns < self.width)
        return np.where(inside, rows, -1), np.where(inside, columns, -1)

    def __reduce__(self) -> tuple:
        return View, (self.width, self.height, self._packed, self.rivals, self._corner, self._full)


class Look(NamedTuple):
    """Dove guarda una decisione: vista (o il suo numero in un elenco), cella propria e celle delle opzioni (-1 = nessuna)."""

    view: Union[View, int]
    at: int
    cells: np.ndarray


def look_of(decision: dict) -> Optional[Look]:
    """Sguardo di una decisione del motore; None se il motore non ha mandato la vista."""
    if decision.get("view") is None:
        return None
    cells = decision.get("cells") or [-1] * len(decision["options"])
    return Look(decision["view"], decision.get("at", -1), np.asarray(cells, dtype=np.int32))


def detach_views(rows: Sequence[dict], views: list[View]) -> list[dict]:
    """Sostituisce in ogni decisione codificata la vista col suo numero in `views`, che viene allungato: le decisioni di un turno la condividono."""
    known = {id(view): i for i, view in enumerate(views)}
    result = []
    for row in rows:
        *encoded, look = row["encoded"]
        if isinstance(look, Look):
            if id(look.view) not in known:
                known[id(look.view)] = len(views)
                views.append(look.view)
            row = {**row, "encoded": (*encoded, look._replace(view=known[id(look.view)]))}
        result.append(row)
    return result


class HexConv(nn.Conv2d):
    """Convoluzione sui sei vicini: nelle coordinate del gioco (1, -1) e (-1, 1) non sono caselle adiacenti."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__(channels, channels, 3, padding=dilation, dilation=dilation)
        shape = torch.ones(3, 3)
        shape[0, 2] = shape[2, 0] = 0.0
        self.register_buffer("shape", shape, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applica la convoluzione."""
        return self._conv_forward(x, self.weight * self.shape, self.bias)


class SightNet(nn.Module):
    """
    Guarda tutta la mappa e tutti i rivali e ne ricava un contributo allo stato e uno a ogni opzione.

    Alla nascita i due contributi sono nulli: aggiungerla a una rete addestrata non ne cambia le scelte.
    """

    def __init__(self, scales: Sequence[float], cards: int, channels: int, hidden: int) -> None:
        """
        Args:
            scales: per ogni livello della mappa, il valore che vale 1.
            cards: numeri che descrivono un rivale.
            hidden: dimensione dei contributi.
        """
        super().__init__()
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32).view(1, -1, 1, 1), persistent=False)
        self.channels = channels
        self.stem = nn.Conv2d(len(scales), channels, 1)
        self.layers = nn.ModuleList(HexConv(channels, d) for d in _DILATIONS)
        self.cards = nn.Linear(cards, 2 * channels)
        self.cards_out = nn.Linear(2 * channels, 2 * channels)
        self.to_state = nn.Linear(3 * channels + 4 * channels, hidden)
        self.to_option = nn.Linear(channels, hidden)
        for head in (self.to_state, self.to_option):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _see(self, views: Sequence[View]) -> tuple[torch.Tensor, torch.Tensor]:
        """(mappa elaborata, riassunto di mappa e rivali) per ogni vista; mappe diverse vengono portate alla stessa misura."""
        height, width = max(v.height for v in views), max(v.width for v in views)
        raw = np.zeros((len(views), self.scales.shape[1], height, width), dtype=np.float32)
        for row, view in zip(raw, views):
            row[:, :view.height, :view.width] = view.grid()
        maps = (torch.from_numpy(raw) / self.scales).contiguous(memory_format=torch.channels_last)  # ordine più veloce per le convoluzioni
        explored = (maps[:, :1] > 0).float()
        x = F.relu(self.stem(maps)) * explored
        for layer in self.layers:  # le celle ignote restano a zero, altrimenti lo spazio aggiunto sporcherebbe i bordi
            x = (x + F.relu(layer(x))) * explored
        mean = x.sum((2, 3)) / explored.sum((2, 3)).clamp(min=1.0)
        return x, torch.cat([mean, x.amax((2, 3)), self._rivals(views)], dim=1)

    def _rivals(self, views: Sequence[View]) -> torch.Tensor:
        """Riassunto dei rivali, qualunque sia il loro numero e ordine: media e massimo delle loro schede."""
        most = max(1, max(len(v.rivals) for v in views))
        cards = np.zeros((len(views), most, self.cards.in_features), dtype=np.float32)
        present = np.zeros((len(views), most, 1), dtype=np.float32)
        for i, view in enumerate(views):
            if len(view.rivals):
                cards[i, :len(view.rivals)] = np.sign(view.rivals) * np.log1p(np.abs(view.rivals)) / 5.0
                present[i, :len(view.rivals)] = 1.0
        mask = torch.from_numpy(present)
        x = F.relu(self.cards_out(F.relu(self.cards(torch.from_numpy(cards))))) * mask
        return torch.cat([x.sum(1) / mask.sum(1).clamp(min=1.0), x.amax(1)], dim=1)

    def forward(self, looks: Sequence[Look], options: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            looks: uno per decisione, con le viste vere e non i loro numeri.
            options: numero di opzioni a cui allungare gli elenchi più corti.

        Returns:
            (contributo allo stato [decisioni, hidden], contributo alle opzioni [decisioni, options, hidden]).
        """
        unique = list({id(look.view): look.view for look in looks}.values())
        if len(unique) == 1 and not torch.is_grad_enabled():  # in partita ogni turno pone molte domande sulla stessa vista
            memo = unique[0].memo
            if id(self) not in memo:
                memo[id(self)] = self._see(unique)
            maps, summaries = memo[id(self)]
        else:
            maps, summaries = self._see(unique)
        row = {id(view): i for i, view in enumerate(unique)}
        width = maps.shape[3]
        index = torch.tensor([row[id(look.view)] for look in looks])
        cells = np.full((len(looks), 1 + options), -1, dtype=np.int64)  # prima la cella della decisione, poi quelle delle opzioni
        for target, look in zip(cells, looks):
            flat = np.concatenate([[look.at], look.cells])
            rows, columns = look.view.locate(flat)
            target[:len(flat)] = np.where(rows < 0, -1, rows * width + columns)
        where = torch.from_numpy(cells)
        local = maps.flatten(2).transpose(1, 2)[index[:, None], where.clamp(min=0)] * (where >= 0).unsqueeze(-1)
        return self.to_state(torch.cat([summaries[index], local[:, 0]], dim=1)), self.to_option(local[:, 1:])
