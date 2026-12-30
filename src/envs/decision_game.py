"""Partita in memoria nella JVM, una decisione alla volta (protocollo di RlSession.kt)."""

import json
import subprocess
import threading
from pathlib import Path
from typing import Callable, Iterable, Optional

from src.agents.sight import View
from src.utils.live_view import LiveView
from src.utils.scenarios import Scenario

Chooser = Callable[[dict], int]
Keeper = Callable[[dict], Optional[dict]]
Saver = Callable[[int], Optional[Path]]


class EngineError(RuntimeError):
    """Il motore ha risposto con un errore, è morto o non risponde."""


class DecisionGame:
    """Un processo JVM che gioca partite complete; riavviato da solo se muore."""

    def __init__(self, jar_path: str, java_path: str = "java", java_options: Optional[list[str]] = None,
                 timeout: float = 180, nations: Optional[list[str]] = None, folder: Optional[Path] = None) -> None:
        """
        Args:
            folder: cartella di lavoro della JVM, dove il motore cerca le mod (sottocartella `mods`); None = quella corrente.
        """
        self._folder = folder
        jar_path = str(Path(jar_path).resolve()) if folder else jar_path
        self._command = [java_path, *(java_options or []), "-jar", jar_path, "--server"]
        self._timeout = timeout
        self._nations = nations
        self._process: Optional[subprocess.Popen] = None
        self.slot = 0  # numero della JVM quando se ne usano più insieme

    @classmethod
    def from_config(cls, config: dict, folder: Optional[Path] = None) -> "DecisionGame":
        """Costruisce il gioco dalle sezioni `decision` e `unciv` del config; per `folder` vedi il costruttore.

        Se le partite varie usano una mod, senza `folder` vale la cartella indicata lì.
        """
        mod = config["decision"].get("mod")
        if folder is None and mod:
            folder = Path(mod["folder"])
        unciv = config.get("unciv", {})
        return cls(config["decision"]["jar_path"], unciv.get("java_path", "java"),
                   unciv.get("java_options"), config["decision"]["timeout"],
                   config["decision"].get("scenarios", {}).get("nations"), folder)

    def vocabulary(self, mod: Optional[str] = None) -> dict:
        """Elenchi stabili del ruleset (con le aggiunte di `mod`), più le civiltà del config."""
        self._send("vocab" + (f" {mod.replace(' ', '_')}" if mod else ""))
        names = json.loads(self._read(("V ",))[2:])
        return {**names, "nations": self._nations} if self._nations else names

    def play(self, difficulty: str, seed: int, opponent: str, max_turns: int,
             types: Iterable[str] = (), choose: Optional[Chooser] = None,
             live: Optional[LiveView] = None, live_turns: int = 0,
             scenario: Optional[Scenario] = None, keep: Optional[Keeper] = None,
             save: Optional[Saver] = None, save_turns: int = 0) -> tuple[list[dict], dict]:
        """
        Gioca una partita.

        Args:
            types: decisioni affidate a `choose`; vuoto = il motore gioca da solo e tutto viene registrato.
            choose: riceve la decisione e restituisce l'indice dell'opzione.
            live: se presente, riceve un'istantanea della partita ogni `live_turns` turni.
            scenario: civiltà, avversari, mappa ed eventuali velocità e durata; sostituisce `opponent` (e `max_turns`). Senza, duello dell'India su mappa Tiny.
            keep: cosa conservare di ogni decisione (None = nulla); le decisioni complete di una partita occupano centinaia di MB.
            save: riceve il turno ogni `save_turns` turni e dice in quale file salvare la partita (None = non salvarla); vedi `resume`. Non insieme a `live`.

        Returns:
            (decisioni, risultato); con `choose` ogni decisione contiene anche "action".
        """
        types = list(types)
        if bool(types) != (choose is not None):
            raise ValueError("types e choose vanno indicati insieme")
        if live and save:
            raise ValueError("live e save non vanno insieme")
        every = live_turns if live else save_turns if save else 0
        setting = ""
        if scenario:
            opponent, setting = scenario.arguments
            max_turns = scenario.max_turns or max_turns
        self._send(f"play {difficulty} {seed} {opponent} {max_turns} {','.join(types) or '-'}"
                   + (f" {every} {setting}" if setting else f" {every}" if every else ""))
        if live:
            if scenario:
                rival = scenario.opponents[0] if len(scenario.opponents) == 1 else f"Primo di {len(scenario.opponents)} rivali"
                live.start(seed, difficulty, rival, max_turns, scenario.nation, f"{scenario.map_type}, {scenario.map_size}")
            else:
                live.start(seed, difficulty, opponent, max_turns)
        return self._dialogue(choose, live, keep, save)

    def resume(self, source: Path, until: int, types: Iterable[str], choose: Chooser, keep: Optional[Keeper] = None) -> tuple[list[dict], dict]:
        """
        Riprende la partita salvata in `source` da `play` e la gioca fino al turno `until` (o alla fine, se arriva prima).

        `source` non viene modificato, quindi si può riprendere più volte. Restituisce come `play`.
        """
        path = str(Path(source).resolve())
        if " " in path:
            raise ValueError("il protocollo del motore non ammette spazi nei percorsi")
        self._send(f"resume {path} {until} {','.join(types)}")
        return self._dialogue(choose, None, keep)

    def play_turn(self, source: Path, target: Path, nation: str, types: Iterable[str], choose: Chooser,
                  keep: Optional[Keeper] = None, end_turn: bool = True) -> tuple[list[dict], dict]:
        """
        Gioca un solo turno di `nation` nella partita salvata in `source` e scrive il risultato in `target`.
        Senza `end_turn` fa solo le mosse: il turno resta aperto.

        `source` non viene modificato. Se non è il turno di `nation` solleva EngineError e `target` non viene scritto.
        Restituisce come `play` (decisioni, esito); nell'esito "next" è la civiltà a cui tocca dopo.
        """
        paths = [str(Path(path).resolve()) for path in (source, target)]
        if any(" " in path for path in paths):
            raise ValueError("il protocollo del motore non ammette spazi nei percorsi")
        self._send(f"playturn {paths[0]} {paths[1]} {nation.replace(' ', '_')} {','.join(types)}" + ("" if end_turn else " moves"))
        return self._dialogue(choose, None, keep)

    def _dialogue(self, choose: Optional[Chooser], live: Optional[LiveView], keep: Optional[Keeper],
                  save: Optional[Saver] = None) -> tuple[list[dict], dict]:
        """Risponde alle domande del motore fino alla riga di fine."""
        decisions: list[dict] = []
        view: Optional[View] = None
        while True:
            line = self._read(("D ", "Q ", "E ", "M ", "W "))
            payload = self._parse(line)
            if line[0] == "W":
                if view:
                    view.memo.clear()  # serviva solo a rispondere in fretta alle domande del suo turno
                view = View.from_engine(payload)
                continue
            if view and line[0] in "DQ":
                payload["view"] = view
            if line[0] == "M":
                if live:
                    live.snapshot(payload)
                if save and (path := save(payload["turn"])):
                    path = str(Path(path).resolve())
                    if " " in path:
                        raise ValueError("il protocollo del motore non ammette spazi nei percorsi")
                    self._send(f"save {path}")
                self._send("go")
                continue
            if line[0] == "E":
                if live:
                    live.finish(payload)
                if view:
                    view.memo.clear()
                return decisions, payload
            if line[0] == "Q":
                payload["action"] = int(choose(payload))
                self._send(f"act {payload['action']}")
                if live:
                    live.decision(payload, payload["action"])
            kept = keep(payload) if keep else payload
            if kept is not None:
                decisions.append(kept)

    def close(self) -> None:
        """Termina la JVM."""
        process, self._process = self._process, None
        if process is not None:
            process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()

    def _start(self) -> None:
        self._process = subprocess.Popen(
            self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # mai PIPE senza lettore: bloccherebbe la JVM
            text=True, encoding="utf-8", errors="replace", bufsize=1, cwd=self._folder)
        self._read(("READY",))

    def _send(self, command: str) -> None:
        if self._process is None or self._process.poll() is not None:
            self.close()
            self._start()
        try:
            self._process.stdin.write(command + "\n")
            self._process.stdin.flush()
        except OSError as error:
            self.close()
            raise EngineError(f"JVM terminata: {error}") from error

    def _parse(self, line: str) -> dict:
        """Contenuto di una riga; se è illeggibile la mostra e chiude la JVM, così la partita viene ritentata."""
        try:
            return json.loads(line[2:])
        except json.JSONDecodeError as error:
            print(f"riga del motore illeggibile ({error}), lunga {len(line)}: {line[:60]!r} ... {line[-200:]!r}", flush=True)
            self.close()
            raise EngineError(f"riga illeggibile: {error}") from error

    def _read(self, prefixes: tuple[str, ...]) -> str:
        """Prossima riga del protocollo; uccide la JVM se tace oltre il timeout."""
        process = self._process
        watchdog = threading.Timer(self._timeout, process.kill)
        watchdog.start()
        try:
            for line in iter(process.stdout.readline, ""):
                if not line.endswith("\n"):  # la JVM è morta mentre scriveva: riga tronca
                    break
                if line.startswith(prefixes):
                    return line.rstrip("\n")
                if line.startswith("error"):
                    raise EngineError(line.strip())
        finally:
            watchdog.cancel()
        self.close()
        raise EngineError("JVM terminata o bloccata")
