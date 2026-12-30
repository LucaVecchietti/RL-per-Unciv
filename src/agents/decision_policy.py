"""Reti che assegnano un punteggio a ogni opzione legale di una decisione, più una stima di vittoria."""

from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
from torch import nn

from src.agents.sight import Look, SightNet, look_of

RANKING_SIZE = 10
_STATS = 7            # rese di una città (ordine di Stat nel motore)
_CITY_NUMBERS = 17    # numeri descrittivi della città (RlSession.describeCity)
_CONSTRUCTION_KINDS = 6
_WORLD = 6            # rivali e mappa (RlSession.describe)
_PURCHASE_KINDS = 8    # generi di acquisto (RlSession.describePurchase)
_RESOURCES = 4         # nessuna, bonus, strategica, lusso
_PLACE_NUMBERS = 19    # descrizione della città in cui si compra (RlSession.describePlace)
_RESERVES = 6          # riserve di oro e fede, unità possedute
_RELIGION = 9          # stato della religione (RlSession.describeReligion), il primo numero è la fase
_RELIGION_STATES = 6
_TILE_NUMBERS = 20     # descrizione di una casella (RlUnits.View.tile)
_UNIT_NUMBERS = 20     # descrizione dell'unità (RlUnits.View.describe), seguita dalla sua casella
_PURPOSES = 18         # scopi di un'unità: l'opzione è il primo passo verso ciascuno? (RlUnits.withPurposes)
_ACTION_NUMBERS = 8    # numeri propri di attacchi e miglioramenti

Encoded = tuple  # (stato, indici delle opzioni, caratteristiche delle opzioni) e, per le reti che vedono la mappa, uno sguardo (Look)


def _squash(values: Sequence[float]) -> np.ndarray:
    """Comprime grandezze di scala molto diversa mantenendo il segno."""
    array = np.asarray(values, dtype=np.float32)
    return np.sign(array) * np.log1p(np.abs(array)) / 5.0


def _sharp(values: np.ndarray) -> np.ndarray:
    """Copia a scala piena dei valori vicini a zero: "nessun colono in giro" contro "uno" è una soglia, che `_squash` appiattisce."""
    return np.clip(values, -2.0, 2.0) / 2.0


def _owned(index: dict[str, int], names: Iterable[str]) -> np.ndarray:
    """Vettore 0/1 dei nomi posseduti (quelli sconosciuti sono ignorati)."""
    owned = np.zeros(len(index), dtype=np.float32)
    owned[[index[n] for n in names if n in index]] = 1.0
    return owned


def merge_vocabularies(old: dict, new: dict) -> dict:
    """Elenchi di `old` con in coda le voci che compaiono solo in `new`. Le somiglianze servono solo all'unione e non restano."""
    def name(entry: object) -> object:
        return entry if isinstance(entry, str) else entry[0]
    merged = {}
    for key in dict.fromkeys([*old, *new]):
        if key != "similar":
            present = {name(entry) for entry in old.get(key, [])}
            merged[key] = [*old.get(key, []), *(entry for entry in new.get(key, []) if name(entry) not in present)]
    return merged


class CivEncoder:
    """Decisioni di civiltà: tecnologie e politiche."""

    domain = "civ"
    types = ("tech", "freetech", "policy")
    option_features = 2
    recorded: tuple[str, ...] = ()  # tipi da chiedere al motore per registrare il maestro; vuoto = gli stessi di `types`
    _scalars = 6 + 2 * RANKING_SIZE + 6 + 3

    def __init__(self, vocabulary: dict) -> None:
        self.vocabulary = vocabulary
        entries = vocabulary["techs"] + vocabulary["policies"]
        self.index = {name: i for i, (name, _) in enumerate(entries)}
        self.level = np.array([level for _, level in entries], dtype=np.float32) / 10.0

    @property
    def setting_size(self) -> int:
        """Dimensione di `_setting`: 0 per le reti nate per il solo duello, che non hanno l'elenco delle civiltà."""
        return (_WORLD + len(self.vocabulary["nations"]) if "nations" in self.vocabulary else 0) + len(self._victory_index) + len(self._threat_index)

    @property
    def _victory_index(self) -> dict[object, int]:
        """Posizioni di `RlVictory.describe`: vittoria a tempo attiva, turni rimasti, poi (noi, miglior rivale) per vittoria. Vuoto = rete più vecchia."""
        if "victories" not in self.vocabulary:
            return {}
        names = ["limited", "left", *((who, name) for name in self.vocabulary["victories"] for who in ("me", "rival"))]
        return {name: i for i, name in enumerate(names)}

    def _victory(self, decision: dict) -> list[np.ndarray]:
        """Quanto manca alle vittorie; zeri se il motore non lo dice. In fondo allo stato, prima della minaccia."""
        size = len(self._victory_index)
        if not size:
            return []
        values = np.asarray(decision.get("victory") or [0.0] * size, dtype=np.float32)
        values[1] /= 500
        return [values]

    @property
    def _threat_index(self) -> dict[str, int]:
        """Posizioni di `RlThreat.describe`: forza, vicinanza e numero dei rivali, difese nostre. Vuoto = rete più vecchia."""
        return {name: i for i, name in enumerate(self.vocabulary.get("threats", []))}

    def _threat(self, decision: dict) -> list[np.ndarray]:
        """Quanto siamo in pericolo; zeri se il motore non lo dice. Sempre in fondo allo stato."""
        size = len(self._threat_index)
        return [_squash(decision.get("threat") or [0.0] * size)] if size else []

    def _setting(self, decision: dict) -> list[np.ndarray]:
        """In che partita siamo: rivali, mappa e civiltà. Sempre in coda allo stato (vedi `DecisionPolicy.extended`)."""
        if "nations" not in self.vocabulary:
            return [*self._victory(decision), *self._threat(decision)]
        nations = {name: i for i, name in enumerate(self.vocabulary["nations"])}
        return [_squash(decision["world"]), _owned(nations, [decision["nation"]]), *self._victory(decision), *self._threat(decision)]

    @property
    def state_size(self) -> int:
        """Dimensione del vettore di stato."""
        return self._scalars + len(self.types) + len(self.index) + self.setting_size

    def _named_blocks(self) -> list[tuple[int, dict[str, int]]]:
        """Blocchi dello stato con una posizione per nome: (inizio, indice dei nomi)."""
        return [(self._scalars + len(self.types), getattr(self, "known", self.index))]

    def state_labels(self) -> list[object]:
        """Un'etichetta per ogni posizione dello stato, uguale tra encoder con vocabolari diversi: (blocco, nome) oppure un numero."""
        blocks = self._named_blocks()
        blocks = list(enumerate(blocks))
        threat = self.state_size - len(self._threat_index)
        end = threat - len(self._victory_index)
        if "nations" in self.vocabulary:
            nations = {name: i for i, name in enumerate(self.vocabulary["nations"])}
            blocks.append((len(blocks), (end - len(nations), nations)))
        blocks.append(("victory", (end, self._victory_index)))
        blocks.append(("threat", (threat, self._threat_index)))
        labels: list[object] = [None] * self.state_size
        for block, (start, index) in blocks:
            for name, i in index.items():
                labels[start + i] = (block, name)
        plain = iter(range(self.state_size))
        return [next(plain) if label is None else label for label in labels]

    def _civ_state(self, decision: dict) -> list[np.ndarray]:
        if decision["type"] not in self.types:
            raise ValueError(f"tipo di decisione sconosciuto: {decision['type']}")
        head = [decision["turn"] / 500, decision["era"] / 8, decision["cities"] / 10,
                float(decision["war"]), float(decision["known"]), 1.0]
        return [np.asarray(head, dtype=np.float32), _squash(decision["me"]),
                _squash(decision["opp"] or [0] * RANKING_SIZE), _squash(decision["income"]),
                _squash(decision["culture"])]

    def encode(self, decision: dict) -> Encoded:
        """Restituisce (stato, indici delle opzioni, caratteristiche delle opzioni)."""
        kind = np.array([float(decision["type"] == name) for name in self.types], dtype=np.float32)
        state = np.concatenate([*self._civ_state(decision), kind,
                                _owned(self.index, decision["techs"] + decision["policies"]), *self._setting(decision)])
        ids = np.array([self.index[name] for name, _ in decision["options"]], dtype=np.int64)
        costs = _squash([cost for _, cost in decision["options"]])
        return state, ids, np.stack([costs, self.level[ids]], axis=1)


class CityEncoder(CivEncoder):
    """Decisioni di città: cosa costruire. Lo stato aggiunge la città a quello della civiltà."""

    domain = "city"
    types = ("build",)
    option_features = 6 + _STATS + _CONSTRUCTION_KINDS + 1

    def __init__(self, vocabulary: dict) -> None:
        super().__init__(vocabulary)
        self.known = self.index
        self.index = {name: i for i, name in enumerate(
            vocabulary["buildings"] + vocabulary["units"] + vocabulary["perpetual"])}

    @property
    def state_size(self) -> int:
        """Dimensione del vettore di stato."""
        return self._scalars + len(self.known) + _STATS + _CITY_NUMBERS + 2 * len(self.index) + self.setting_size

    def _named_blocks(self) -> list[tuple[int, dict[str, int]]]:
        buildings = self._scalars + len(self.known) + _STATS + _CITY_NUMBERS
        return [(self._scalars, self.known), (buildings, self.index), (buildings + len(self.index), self.index)]

    def encode(self, decision: dict) -> Encoded:
        """Restituisce (stato, indici delle opzioni, caratteristiche delle opzioni)."""
        city, options = decision["city"], decision["options"]
        state = np.concatenate([
            *self._civ_state(decision), _owned(self.known, decision["techs"] + decision["policies"]),
            _squash(city["stats"]), _squash(city["numbers"]),
            _owned(self.index, city["buildings"]), _owned(self.index, city["elsewhere"]), *self._setting(decision)])
        ids = np.array([self.index[o[0]] for o in options], dtype=np.int64)
        values = np.array([o[1:] for o in options], dtype=np.float32)
        kinds = np.eye(_CONSTRUCTION_KINDS, dtype=np.float32)[values[:, 2].astype(int)]
        elsewhere = np.array([[float(o[0] in city["elsewhere"])] for o in options], dtype=np.float32)
        return state, ids, np.concatenate([_squash(np.delete(values, 2, axis=1)), kinds, elsewhere], axis=1)


class BuyEncoder(CivEncoder):
    """Acquisti con oro e fede: ogni opzione è "non comprare" oppure un oggetto (o una casella) in una città."""

    domain = "buy"
    types = ("buygold", "buyfaith")
    option_features = 9 + _STATS + _PURCHASE_KINDS + _RESOURCES + _PLACE_NUMBERS

    def __init__(self, vocabulary: dict) -> None:
        super().__init__(vocabulary)
        self.known = self.index
        self.index = {name: i for i, name in enumerate(
            vocabulary["buildings"] + vocabulary["units"] + ["Nothing", "Tile"])}

    @property
    def state_size(self) -> int:
        """Dimensione del vettore di stato."""
        return self._scalars + len(self.types) + len(self.known) + _RESERVES + _RELIGION_STATES + _RELIGION - 1 + self.setting_size

    def encode(self, decision: dict) -> Encoded:
        """Restituisce (stato, indici delle opzioni, caratteristiche delle opzioni)."""
        kind = np.array([float(decision["type"] == name) for name in self.types], dtype=np.float32)
        state = np.concatenate([
            *self._civ_state(decision), kind, _owned(self.known, decision["techs"] + decision["policies"]),
            _squash(decision["reserves"]), np.eye(_RELIGION_STATES, dtype=np.float32)[decision["religion"][0]],
            _squash(decision["religion"][1:]), *self._setting(decision)])
        options = decision["options"]
        ids = np.array([self.index[o[0]] for o in options], dtype=np.int64)
        values = np.array([o[1:] for o in options], dtype=np.float32)
        place, kinds, cost, current, resource, wonder = (values[:, i] for i in (0, 1, 2, 3, 10, 11))
        reserve = decision["reserves"][self.types.index(decision["type"])]
        # l'ultima riga, tutta zeri, vale per l'opzione senza città (indice -1)
        places = _squash(np.array([*decision["places"], [0] * _PLACE_NUMBERS], dtype=np.float32))
        features = np.concatenate([
            np.stack([cost / max(reserve, 1), current, wonder], axis=1),
            _squash(np.concatenate([cost[:, None], values[:, 4:9]], axis=1)), _squash(values[:, 12:]),
            np.eye(_PURCHASE_KINDS, dtype=np.float32)[kinds.astype(int)],
            np.eye(_RESOURCES, dtype=np.float32)[resource.astype(int)], places[place.astype(int)]], axis=1)
        return state, ids, features.astype(np.float32)


class ManageEncoder(CivEncoder):
    """Altre decisioni di città: coloni, difesa, città conquistate, annessioni, vendite, orientamento dei cittadini."""

    domain = "manage"
    types = ("settler", "defend", "conquest", "annex", "raze", "sell", "focus")
    actions = ("Nothing", "Puppet", "Annex", "Raze", "Liberate", "NoFocus", "FoodFocus", "ProductionFocus", "GoldFocus",
               "ScienceFocus", "CultureFocus", "FaithFocus", "GoldGrowthFocus", "ProductionGrowthFocus")
    _raw_numbers = 11            # numeri propri di un'opzione: il significato dipende dal tipo, i mancanti valgono 0
    _numbers = 2 * _raw_numbers  # gli stessi, compressi e a soglia netta
    option_features = _numbers + _PLACE_NUMBERS + len(types)

    def __init__(self, vocabulary: dict) -> None:
        super().__init__(vocabulary)
        self.known = self.index
        self.index = {name: i for i, name in enumerate([*vocabulary["buildings"], *vocabulary["units"], *self.actions])}

    @property
    def state_size(self) -> int:
        """Dimensione del vettore di stato."""
        return self._scalars + len(self.types) + len(self.known) + _WORLD + _PLACE_NUMBERS + self.setting_size

    def encode(self, decision: dict) -> Encoded:
        """Restituisce (stato, indici delle opzioni, caratteristiche delle opzioni)."""
        kind = np.array([float(decision["type"] == name) for name in self.types], dtype=np.float32)
        nowhere = [0] * _PLACE_NUMBERS
        state = np.concatenate([
            *self._civ_state(decision), kind, _owned(self.known, decision["techs"] + decision["policies"]),
            _squash(decision["world"]), _squash(decision["place"] or nowhere), *self._setting(decision)])
        options = decision["options"]
        ids = np.array([self.index[o[0]] for o in options], dtype=np.int64)
        numbers = np.zeros((len(options), self._raw_numbers), dtype=np.float32)
        for row, option in zip(numbers, options):
            row[:len(option) - 2] = option[2:]
        places = np.array([*decision["places"], nowhere], dtype=np.float32)[[int(o[1]) for o in options]]
        return state, ids, np.concatenate([_squash(numbers), _sharp(numbers), _squash(places), np.tile(kind, (len(options), 1))], axis=1)


class ArmyEncoder(ManageEncoder):
    """Decisioni militari collegate alle unità: promozioni, potenziamenti, bombardamenti delle città."""

    domain = "army"
    types = ("promote", "upgrade", "bombard")
    actions = ("Nothing", "Attack")
    option_features = ManageEncoder._numbers + _PLACE_NUMBERS + len(types)

    def __init__(self, vocabulary: dict) -> None:
        super().__init__(vocabulary)
        names = dict.fromkeys([*vocabulary["promotions"], *vocabulary["units"], *self.actions])
        self.index = {name: i for i, name in enumerate(names)}


class GovernEncoder(ManageEncoder):
    """Decisioni di governo: proposte ai rivali e risposte alle loro, voto, credenze, grandi personaggi, risorse per l'astronave."""

    domain = "govern"
    types = ("diplo", "answer", "vote", "belief", "greatperson", "space")
    actions = ("Nothing", "DeclareWar", "PrepareWar", "Peace", "Friendship", "Denounce", "Embassy", "OpenBorders", "ResearchAgreement",
               "DefensivePact", "Luxuries", "AskHelp", "JoinWar", "TeamWar", "Refuse", "Accept", "Counteroffer", "DontSpyOnUs",
               "DoNotSettleNearUs", "DoNotSpreadReligion", "DoNotAttackUs", "Vote", "FreeResource")
    _raw_numbers = 34  # suggerimento dell'automazione, valore, scambio (7), terzo coinvolto (3), rivale (22): vedi RlDiplomacy.kt
    _numbers = 2 * _raw_numbers
    option_features = _numbers + _PLACE_NUMBERS + len(types)

    def __init__(self, vocabulary: dict) -> None:
        super().__init__(vocabulary)
        self.index = {name: i for i, name in enumerate(dict.fromkeys([*self.actions, *vocabulary["beliefs"], *vocabulary["units"]]))}


class MinorEncoder(ManageEncoder):
    """Rapporti con le città-stato e spie."""

    domain = "minor"
    types = ("citystate", "spy", "coup")
    actions = ("Nothing", "Peace", "Protect", "StopProtecting", "Gift250", "Gift500", "Gift1000", "TributeGold", "TributeWorker", "Marry",
               "DeclareWar", "PrepareWar", "Stay", "MoveSpy", "Coup")
    _raw_numbers = 25  # suggerimento dell'automazione, 2 numeri dell'azione, città-stato (22) oppure città della spia: vedi RlMinor.kt
    _numbers = 2 * _raw_numbers
    option_features = _numbers + _PLACE_NUMBERS + len(types)

    def __init__(self, vocabulary: dict) -> None:
        super().__init__(vocabulary)
        self.index = {name: i for i, name in enumerate(self.actions)}


class UnitEncoder(CivEncoder):
    """Azioni di un'unità: fermarsi, muoversi, attaccare, costruire, azioni speciali."""

    domain = "unit"
    types = ("unit",)
    recorded = ("unit", "teach")  # "teach": il motore indica anche cosa farebbe l'automazione con quell'unità
    actions = ("Skip", "Move", "Attack", "Pillage", "DisbandUnit", "SetUp", "FoundCity", "Repair", "HurryResearch", "HurryPolicy",
               "HurryWonder", "HurryBuilding", "ConductTradeMission", "FoundReligion", "EnhanceReligion", "CreateImprovement",
               "SpreadReligion", "RemoveHeresy", "TriggerUnique", "AddInCapital", "Transform", "AirSweep", "Nuke")
    option_features = 2 * _TILE_NUMBERS + _PURPOSES + _ACTION_NUMBERS

    def __init__(self, vocabulary: dict) -> None:
        super().__init__(vocabulary)
        self.units = {name: i for i, name in enumerate(vocabulary["units"])}
        self.index = {name: i for i, name in enumerate(dict.fromkeys([*self.actions, *vocabulary["improvements"]]))}

    @property
    def state_size(self) -> int:
        """Dimensione del vettore di stato."""
        return self._scalars + len(self.units) + _UNIT_NUMBERS + _TILE_NUMBERS + self.setting_size

    def _named_blocks(self) -> list[tuple[int, dict[str, int]]]:
        return [(self._scalars, self.units)]

    def encode(self, decision: dict) -> Encoded:
        """Restituisce (stato, indici delle opzioni, caratteristiche delle opzioni)."""
        numbers = decision["unit_numbers"]
        state = np.concatenate([*self._civ_state(decision), _owned(self.units, [decision["unit"]]), _squash(numbers),
                                *self._setting(decision)])
        options = decision["options"]
        ids = np.array([self.index[o[0]] for o in options], dtype=np.int64)
        values = np.zeros((len(options), _TILE_NUMBERS + _PURPOSES + _ACTION_NUMBERS), dtype=np.float32)
        for row, option in zip(values, options):
            row[:len(option) - 1] = option[1:]
        purposes = values[:, _TILE_NUMBERS:_TILE_NUMBERS + _PURPOSES].copy()
        values = _squash(values)
        values[:, _TILE_NUMBERS:_TILE_NUMBERS + _PURPOSES] = purposes
        # quanto ogni casella è meglio o peggio di quella attuale: è ciò che decide uno spostamento
        change = values[:, :_TILE_NUMBERS] - _squash(numbers[_UNIT_NUMBERS:])
        return state, ids, np.concatenate([values, change], axis=1)


ENCODERS = {encoder.domain: encoder for encoder in (CivEncoder, CityEncoder, BuyEncoder, ManageEncoder, ArmyEncoder, UnitEncoder,
                                               GovernEncoder, MinorEncoder)}


def collate(encoded: Sequence[Encoded]) -> tuple:
    """Unisce decisioni con numero diverso di opzioni: (stati, indici, caratteristiche, maschera) e, se ci sono, l'elenco degli sguardi."""
    looks = [row[3] for row in encoded if len(row) > 3]
    encoded = [row[:3] for row in encoded]
    width = max(len(ids) for _, ids, _ in encoded)
    states = torch.from_numpy(np.stack([state for state, _, _ in encoded]).astype(np.float32))
    ids = np.zeros((len(encoded), width), dtype=np.int64)
    features = np.zeros((len(encoded), width, encoded[0][2].shape[1]), dtype=np.float32)
    mask = np.zeros((len(encoded), width), dtype=bool)
    for row, (_, option_ids, option_features) in enumerate(encoded):
        n = len(option_ids)
        ids[row, :n], features[row, :n], mask[row, :n] = option_ids, option_features, True
    return states, torch.from_numpy(ids), torch.from_numpy(features), torch.from_numpy(mask), *([looks] if looks else [])


class DecisionPolicy(nn.Module):
    """Punteggio per opzione (le opzioni non legali non esistono) e logit di vittoria."""

    def __init__(self, encoder: CivEncoder, hidden: int, embedding: int, sight: int = 0) -> None:
        """`sight`: canali con cui guarda la mappa e i rivali (vedi `SightNet`); 0 = non li vede."""
        super().__init__()
        self.encoder = encoder
        self.sizes = {"hidden": hidden, "embedding": embedding, **({"sight": sight} if sight else {})}
        self.trunk = nn.Sequential(nn.Linear(encoder.state_size, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.options = nn.Embedding(len(encoder.index), embedding)
        self.scorer = nn.Sequential(nn.Linear(hidden + embedding + encoder.option_features, hidden), nn.ReLU(),
                                    nn.Linear(hidden, 1))
        self.value = nn.Linear(hidden, 1)
        vocabulary = encoder.vocabulary
        self.sight = SightNet([scale for _, scale in vocabulary["layers"]], len(vocabulary["cards"]), sight, hidden) if sight else None

    def forward(self, states: torch.Tensor, ids: torch.Tensor, features: torch.Tensor,
                mask: torch.Tensor, looks: Optional[Sequence[Look]] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Restituisce (logit delle opzioni, logit di vittoria). Senza `looks` decide come se non vedesse la mappa."""
        hidden, scores = self.features(states, ids, features, looks)
        return self.scorer[1:](scores).squeeze(-1).masked_fill(~mask, -1e9), self.value(hidden).squeeze(-1)

    def features(self, states: torch.Tensor, ids: torch.Tensor, features: torch.Tensor,
                 looks: Optional[Sequence[Look]] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Ciò che la rete ha capito, prima di dare i punteggi: (situazione, ogni opzione in quella situazione), di `hidden` numeri ciascuna."""
        first = self.trunk[0](states)
        if self.sight is not None and looks:
            seen, seen_options = self.sight(looks, ids.shape[1])
            first = first + seen
        hidden = self.trunk[1:](first)
        wide = hidden.unsqueeze(1).expand(-1, ids.shape[1], -1)
        scores = self.scorer[0](torch.cat([wide, self.options(ids), features], dim=-1))
        if self.sight is not None and looks:
            scores = scores + seen_options
        return hidden, scores

    def encode(self, decision: dict) -> Encoded:
        """Come il codificatore, con in più lo sguardo se la rete vede la mappa e il motore l'ha mandata."""
        look = look_of(decision) if self.sight is not None else None
        return (*self.encoder.encode(decision), *([look] if look else []))

    @torch.no_grad()
    def choose(self, decision: dict, sample: bool = False, remember: bool = False) -> int:
        """
        Indice dell'opzione scelta (la migliore, oppure estratta secondo le probabilità).

        Le opzioni che la rete non ha mai conosciuto (altra versione del gioco, mod) non può valutarle: se l'automazione
        ne suggerisce una, o se non ce ne sono altre, vale il suggerimento; altrimenti si sceglie tra quelle conosciute.
        Con `remember`, se conosce tutte le opzioni, lascia nella decisione la codifica usata ("encoded") e la vittoria stimata ("value").
        """
        options = decision["options"]
        known = [i for i, option in enumerate(options) if option[0] in self.encoder.index]
        teacher = max(decision["teacher"], 0)
        if teacher not in known and (decision["teacher"] >= 0 or not known):
            return teacher
        if len(known) < len(options):
            decision = {**decision, "options": [options[i] for i in known]}
            if decision.get("cells"):
                decision["cells"] = [decision["cells"][i] for i in known]
        encoded = self.encode(decision)
        logits, value = self(*collate([encoded]))
        if remember and len(known) == len(options):
            decision.update(encoded=encoded, value=torch.sigmoid(value).item())
        if sample:
            return known[int(torch.distributions.Categorical(logits=logits[0]).sample())]
        return known[int(logits[0].argmax())]

    def extended(self, vocabulary: dict, sight: int = 0) -> "DecisionPolicy":
        """
        Copia che conosce anche i nomi di `vocabulary` (altra versione, mod) e riceve la descrizione della partita (civiltà, rivali, mappa, avanzamento verso le vittorie, minacce).

        Con i soli nomi di prima le scelte non cambiano. Una voce nuova parte uguale a quella a cui somiglia
        (`vocabulary["similar"]`: ciò che sostituisce); senza somiglianze parte neutra: ingresso a zero e opzione media.
        Con `sight` canali comincia anche a vedere la mappa e i rivali, se `vocabulary` li descrive e non li vedeva già.
        """
        similar = vocabulary.get("similar", {})
        merged = merge_vocabularies(self.encoder.vocabulary, vocabulary)
        sizes = {**self.sizes, "sight": self.sizes.get("sight", sight if "layers" in merged else 0)}
        with torch.random.fork_rng():
            torch.manual_seed(0)  # stessi pesi iniziali a ogni avvio: un ciclo di RL interrotto riconosce le sue partite
            policy = DecisionPolicy(type(self.encoder)(merged), **sizes)
        weights = {**policy.state_dict(), **{k: v.clone() for k, v in self.state_dict().items()}}
        for key in ("sight.stem.weight", "sight.cards.weight"):  # livelli o numeri aggiunti in coda: ingresso a zero
            if key in weights and weights[key].shape != policy.state_dict()[key].shape:
                wider = torch.zeros_like(policy.state_dict()[key])
                wider[:, :weights[key].shape[1]] = weights[key]
                weights[key] = wider
        old, new = weights["trunk.0.weight"], torch.zeros_like(policy.trunk[0].weight)
        columns = {label: i for i, label in enumerate(self.encoder.state_labels())}
        for i, label in enumerate(policy.encoder.state_labels()):
            source = columns.get(label)
            if source is None and isinstance(label, tuple):
                source = columns.get((label[0], similar.get(label[1])))
            if source is not None:
                new[:, i] = old[:, source]
        weights["trunk.0.weight"] = new
        options = weights["options.weight"]
        rows = [self.encoder.index.get(name, self.encoder.index.get(similar.get(name))) for name in policy.encoder.index]
        weights["options.weight"] = torch.stack([options.mean(0) if row is None else options[row] for row in rows])
        policy.load_state_dict(weights)
        return policy.eval()

    def save(self, path: Path) -> None:
        """Salva pesi, dimensioni, ambito e vocabolario."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"weights": self.state_dict(), "sizes": self.sizes, "domain": self.encoder.domain,
                    "vocabulary": self.encoder.vocabulary}, path)

    @classmethod
    def load(cls, path: Path) -> "DecisionPolicy":
        """Ricarica una rete salvata con `save` (senza ambito = civiltà, primo formato)."""
        data = torch.load(path, weights_only=True)
        policy = cls(ENCODERS[data.get("domain", "civ")](data["vocabulary"]), **data["sizes"])
        policy.load_state_dict(data["weights"])
        return policy.eval()


class DecisionAgent:
    """Agente completo: ogni tipo di decisione va alla rete del suo ambito."""

    def __init__(self, policies: Iterable[DecisionPolicy]) -> None:
        self._by_type: dict[str, DecisionPolicy] = {}
        policies = list(policies)
        self._views = any(policy.sight is not None for policy in policies)
        for policy in policies:
            for kind in policy.encoder.types:
                if kind in self._by_type:
                    raise ValueError(f"due reti per la stessa decisione: {kind}")
                self._by_type[kind] = policy

    @classmethod
    def load(cls, paths: Iterable[str]) -> "DecisionAgent":
        """Carica una rete per ogni file."""
        return cls(DecisionPolicy.load(Path(path)) for path in paths)

    @property
    def types(self) -> list[str]:
        """Cosa chiedere al motore: i tipi di decisione gestiti e, se una rete vede la mappa, "view"."""
        return [*self._by_type, *(["view"] if self._views else [])]

    def choose(self, decision: dict) -> int:
        """Opzione migliore secondo la rete competente."""
        return self._by_type[decision["type"]].choose(decision)
