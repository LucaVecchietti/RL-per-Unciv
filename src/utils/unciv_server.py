"""Partite multiplayer di Unciv: file delle partite, impostazioni locali e server."""

import base64
import gzip
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


class ServerError(RuntimeError):
    """Il server non risponde o rifiuta la richiesta."""


def decode_game(text: str) -> dict:
    """Contenuto di una partita (o anteprima) salvata, compressa o no."""
    text = text.lstrip("\ufeff").strip()
    if not text.startswith("{"):
        text = gzip.decompress(base64.b64decode(re.sub(r"\s", "", text))).decode("utf-8")
    return json.loads(text)


@dataclass(frozen=True)
class Turn:
    """A che punto è una partita."""

    game_id: str = field(repr=False)  # chi lo conosce può scaricare la partita: mai in log
    number: int
    nation: str
    player_id: str = field(repr=False)

    @classmethod
    def of(cls, text: str) -> "Turn":
        """Legge il turno da una partita salvata."""
        game = decode_game(text)
        nation = game["currentPlayer"]
        owner = next((c.get("playerId", "") for c in game["civilizations"] if nation in (c.get("civID"), c["civName"])), "")
        return cls(game["gameId"], game.get("turns", 0), nation, owner)


class UncivServer:
    """Lettura e scrittura dei file di partita, come fa il gioco (`UncivServerFileStorage`)."""

    def __init__(self, url: str, user_id: str, timeout: float) -> None:
        self._url, self._timeout = url.rstrip("/"), timeout
        # il gioco si identifica così; la password non è gestita: con un account protetto il server rifiuta e ci si ferma
        self._headers = {"User-Agent": "unciv-agent/1.0", "Content-Type": "text/plain", "Authorization": "Basic " + base64.b64encode(f"{user_id}:".encode()).decode()}

    def _request(self, method: str, name: str, data: str | None = None) -> str:
        request = urllib.request.Request(f"{self._url}/files/{name}", method=method, headers=self._headers,
                                         data=None if data is None else data.encode("utf-8"))
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            raise ServerError(f"il server ha risposto {error.code}") from None  # l'indirizzo contiene l'identificativo della partita
        except (urllib.error.URLError, OSError) as error:
            raise ServerError(f"server non raggiungibile: {type(error).__name__}") from None

    def download(self, game_id: str) -> str:
        """Partita com'è adesso sul server."""
        return self._request("GET", game_id)

    def upload(self, game_id: str, game: str, preview: str) -> None:
        """Carica la partita e poi l'anteprima: l'ordine inverso farebbe scaricare agli altri lo stato vecchio."""
        self._request("PUT", game_id, game)
        self._request("PUT", f"{game_id}_Preview", preview)


def read_user_id(settings: Path) -> str:
    """Identificativo dell'utente dalle impostazioni del gioco. Non va mai mostrato."""
    return json.loads(settings.read_text(encoding="utf-8"))["multiplayer"]["userId"]
