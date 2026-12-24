import logging
import subprocess
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class UncivHeadless:
    """
    Manages Unciv headless execution via a persistent JVM server process.

    One process per UncivHeadless instance (one per env_rank). The JVM starts
    once on the first advance_turn() call, then handles all subsequent calls
    via a stdin/stdout command protocol — eliminating ~5s JVM startup per turn.

    Protocol:
        Python → JVM:  "advance <path>\\n" | "move <path> <id> <clock>\\n"
                       | "legalmoves <path> <id>\\n" | "foundcity <path> <id>\\n"
                       | "improve <path> <id>\\n" | "quit\\n"
        JVM → Python:  "READY\\n" (on startup) | "ok <turn>\\n"
                       | "moved <id> <x> <y> <movement>\\n" | "legal <clock>...\\n"
                       | "founded <x> <y>\\n" | "improving <name> <turns>\\n"
                       | "illegal <reason>\\n" | "error <msg>\\n"
    """

    def __init__(
        self,
        jar_path: str,
        timeout: int = 60,
        java_path: str = "java",
        action_timeout: int = 5,
        java_options: Optional[list[str]] = None,
    ) -> None:
        self.jar_path = Path(jar_path)
        # timeout = startup (READY) + advance: comandi che possono essere genuinamente lenti
        self.timeout = timeout
        # action_timeout = comandi-unità (move/found/improve/legalmoves): normale <1s, oltre = hang quasi certo
        self.action_timeout = action_timeout
        self.java_path = java_path
        # opzioni JVM, es. ["-Xmx600m"]: senza tetto ogni JVM può arrivare a 1/4 della RAM
        self.java_options: list[str] = list(java_options or [])
        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        # Ultime righe di stderr della JVM (diagnostica)
        self._stderr_tail: deque[str] = deque(maxlen=50)
        # Numero di riavvii della JVM forzati da un advance fallito (diagnostica)
        self.restart_count: int = 0
        self._validate_jar()

    def _validate_jar(self) -> None:
        """Verify JAR exists before proceeding."""
        if not self.jar_path.exists():
            raise FileNotFoundError(
                f"Unciv.jar non trovato in: {self.jar_path}\n"
                f"Scaricalo da: https://github.com/yairm210/Unciv/releases/latest"
            )

    def _readline_timeout(self, stream, timeout: int) -> Optional[str]:
        """Read one line from stream with timeout. Returns None on timeout."""
        result: list[Optional[str]] = [None]

        def _read() -> None:
            result[0] = stream.readline()

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        t.join(timeout)
        return result[0]

    # Prefissi delle risposte valide del protocollo. Tutto il resto su stdout
    # (log del JVM, es. SoundPlayer$Preloader) va ignorato.
    _RESPONSE_PREFIXES = ("ok ", "error", "moved ", "illegal", "legal", "founded ", "improving ")

    def _terminate_process(self) -> None:
        """Termina il processo JVM, ne attende l'uscita e azzera il riferimento."""
        try:
            self._process.terminate()
            self._process.wait(timeout=5)
        except Exception:
            pass
        self._process = None

    def _read_protocol_response(self, timeout: Optional[float] = None) -> str:
        """
        Legge righe da stdout finché non arriva una risposta del protocollo,
        saltando le righe di log asincrone del JVM (es. SoundPlayer$Preloader).

        `timeout` override (in secondi). Se None, usa `self.timeout` (default).
        """
        eff_timeout = timeout if timeout is not None else self.timeout
        deadline = time.monotonic() + eff_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._terminate_process()
                raise TimeoutError(f"JVM server timeout dopo {eff_timeout}s")
            line = self._readline_timeout(self._process.stdout, max(0.5, remaining))
            if line is None or line == "":
                self._terminate_process()
                raise TimeoutError(f"JVM server timeout/EOF dopo {eff_timeout}s")
            stripped = line.strip()
            if stripped.startswith(self._RESPONSE_PREFIXES):
                return stripped
            # riga di log del JVM → ignora e continua a leggere

    def _drain_stderr(self, stream) -> None:
        """
        Legge stderr finché il processo vive, conservando solo le ultime righe.

        Senza lettore la pipe si riempie e la JVM si blocca sul log successivo:
        era la causa dei timeout su advance (crash Run #29).
        """
        try:
            for line in stream:
                self._stderr_tail.append(line)
        except (OSError, ValueError):
            pass  # stream chiuso alla terminazione del processo

    def _ensure_running(self) -> None:
        """Start persistent JVM server process if not running or dead."""
        if self._process is not None and self._process.poll() is None:
            return

        self._process = subprocess.Popen(
            [self.java_path, *self.java_options, "-jar", str(self.jar_path), "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            bufsize=1,
        )
        self._stderr_tail.clear()
        threading.Thread(target=self._drain_stderr, args=(self._process.stderr,), daemon=True).start()
        # JVM may print log lines to stdout before "READY" — skip them
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            line = self._readline_timeout(self._process.stdout, max(1.0, remaining))
            if line is None or line == "":
                break
            if line.strip() == "READY":
                return
        self._terminate_process()
        stderr_snippet = "".join(self._stderr_tail)[-500:]
        raise RuntimeError(
            f"JVM server non pronto: READY non ricevuto entro {self.timeout}s\n"
            f"stderr: {stderr_snippet}"
        )

    def advance_turn(self, save_path: Path) -> None:
        """
        Advance one game turn via the persistent JVM server process.

        Se la JVM muore o si blocca, ripristina il save originale (potrebbe essere
        stato scritto a metà), riavvia il processo e ritenta una sola volta.
        Una risposta "error" del server è deterministica e non viene ritentata.

        Args:
            save_path: Path to the JSON save file to update in-place.

        Raises:
            FileNotFoundError: If save_path doesn't exist.
            TimeoutError: If JVM server dies or doesn't respond, twice in a row.
            RuntimeError: If JVM server reports an error or returns unexpected response.
        """
        save_path = Path(save_path)
        if not save_path.exists():
            raise FileNotFoundError(f"Save file non trovato: {save_path}")

        self._run_turn_command(save_path, f"advance {save_path.as_posix()}")

    def auto_turns(self, save_path: Path, n_turns: int, strategy: Optional[dict[str, float]] = None) -> None:
        """
        Fa giocare al motore `n_turns` turni della civ umana, seguendo una strategia.

        Args:
            save_path: file di salvataggio da aggiornare in-place.
            n_turns: turni da giocare (il server si ferma prima se la partita finisce).
            strategy: focus del motore (PersonalityValue → 0..10); assenti = 5 (neutro).
        """
        save_path = Path(save_path)
        if not save_path.exists():
            raise FileNotFoundError(f"Save file non trovato: {save_path}")
        command = f"autoturn {save_path.as_posix()} {int(n_turns)}"
        if strategy:
            command += " " + ",".join(f"{k}={float(v)}" for k, v in strategy.items())
        self._run_turn_command(save_path, command)

    def new_duel(self, save_path: Path, difficulty: str, seed: int, opponent: str) -> None:
        """Genera un duello India vs `opponent` (AI) su una mappa determinata da `seed`."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if not save_path.exists():
            save_path.write_text("", encoding="utf-8")
        self._run_turn_command(
            save_path, f"newgame {save_path.as_posix()} {difficulty} {int(seed)} {opponent}"
        )

    def _run_turn_command(self, save_path: Path, command: str) -> None:
        """Esegue un comando lento (risposta "ok <turn>") con un solo retry se la JVM muore."""
        with self._lock:
            snapshot = save_path.read_bytes()
            try:
                response = self._request(command)
            except (TimeoutError, OSError) as first:
                logger.warning("advance fallito (%s): riavvio JVM e ritento", first)
                self._restore_after_failure(save_path, snapshot)
                self.restart_count += 1
                try:
                    response = self._request(command)
                except (TimeoutError, OSError, RuntimeError) as second:
                    self._restore_after_failure(save_path, snapshot)
                    raise TimeoutError(
                        f"advance fallito anche dopo il riavvio della JVM: {second}"
                    ) from second
            if response.startswith("error"):
                raise RuntimeError(f"Unciv headless errore: {response}")
            if not response.startswith("ok "):
                raise RuntimeError(f"Risposta JVM inattesa: {response!r}")

    def _request(self, command: str) -> str:
        """Invia un singolo comando lento e restituisce la risposta grezza."""
        self._ensure_running()
        self._process.stdin.write(command + "\n")
        self._process.stdin.flush()
        return self._read_protocol_response()

    def _restore_after_failure(self, save_path: Path, snapshot: bytes) -> None:
        """Uccide la JVM (attendendone l'uscita) e ripristina il save precedente all'advance."""
        process = self._process
        self._process = None
        if process is not None:
            try:
                process.kill()
                process.wait(timeout=5)
            except Exception:
                pass
        save_path.write_bytes(snapshot)

    def _send_command(self, command: str) -> str:
        """Invia un comando al server JVM persistente e restituisce la risposta (stripped)."""
        with self._lock:
            self._ensure_running()
            self._process.stdin.write(command + "\n")
            self._process.stdin.flush()
            try:
                # comandi-unità (move/legalmoves/foundcity/improve/build_improvement): timeout corto
                return self._read_protocol_response(timeout=self.action_timeout)
            except TimeoutError:
                # JVM bloccata o morta su questo comando: è già stata terminata
                # (verrà riavviata al prossimo comando). Restituisce un esito di errore
                # così il chiamante tratta l'azione come no-op → il training non crasha.
                return "error timeout"

    def move_unit(self, save_path: Path, unit_id: int, clock: int) -> dict:
        """
        Muove un'unità di una casella nella direzione `clock` (2,4,6,8,10,12) via il server.

        Args:
            save_path: file di salvataggio da aggiornare in-place.
            unit_id: id dell'unità (campo `id` nel JSON).
            clock: direzione esagonale (ora di orologio).

        Returns:
            dict: {"success": True, "x", "y", "movement_left"} se riuscito,
                  altrimenti {"success": False, "reason": ...}.
        """
        save_path = Path(save_path)
        response = self._send_command(f"move {save_path.as_posix()} {unit_id} {clock}")
        if response.startswith("moved "):
            parts = response.split()
            return {
                "success": True,
                "x": int(parts[2]),
                "y": int(parts[3]),
                "movement_left": float(parts[4]),
            }
        if response.startswith("illegal"):
            return {"success": False, "reason": response}
        if response.startswith("error "):
            return {"success": False, "reason": response[6:]}
        return {"success": False, "reason": f"risposta inattesa: {response!r}"}

    def legal_moves(self, save_path: Path, unit_id: int) -> list[int]:
        """Restituisce le direzioni (clock) legali per l'unità, lista vuota se nessuna/errore."""
        save_path = Path(save_path)
        response = self._send_command(f"legalmoves {save_path.as_posix()} {unit_id}")
        if response.startswith("legal"):
            return [int(c) for c in response.split()[1:]]
        return []

    def _parse_improving_response(self, response: str) -> dict:
        """
        Parser condiviso per le risposte con prefisso "improving " usate sia
        da `improve` sia da `buildroad`.

        Formato risposta:
            "improving <name...> <turns>"
        dove <name...> può contenere spazi (es. "Oil well").

        Returns:
            dict: {"success": True, "improvement": str, "turns": int} se ok,
                  altrimenti {"success": False, "reason": str}.
        """
        if not response.startswith("improving "):
            return {"success": False, "reason": response}
        parts = response.split()
        # parts[0]="improving", parts[-1]=turni, parts[1:-1]=nome (>=1 token)
        if len(parts) >= 3:
            try:
                turns = int(parts[-1])
            except ValueError:
                return {"success": False, "reason": f"risposta improving malformata: {response!r}"}
            return {"success": True, "improvement": " ".join(parts[1:-1]), "turns": turns}
        return {"success": False, "reason": f"risposta improving malformata: {response!r}"}

    def build_improvement(self, save_path: Path, unit_id: int) -> dict:
        """
        Fa costruire al Worker il miglioramento che connette la risorsa sul suo tile.

        Returns:
            dict: {"success": True, "improvement", "turns"} se avviato,
                  altrimenti {"success": False, "reason": ...}.
        """
        save_path = Path(save_path)
        response = self._send_command(f"improve {save_path.as_posix()} {unit_id}")
        return self._parse_improving_response(response)

    def build_road(self, save_path: Path, unit_id: int) -> dict:
        """
        Fa costruire una strada (Road) al Worker sul tile corrente.

        Il comando server `buildroad <path> <unitId>` riusa lo stesso prefisso
        "improving " di `improve` (vedi Sessione 41 fix), quindi parser unico.

        Args:
            save_path: file di salvataggio da aggiornare in-place.
            unit_id: id dell'unità (campo `id` nel JSON).

        Returns:
            dict: {"success": True, "improvement": "Road", "turns": int} se avviato,
                  altrimenti {"success": False, "reason": ...}.
        """
        save_path = Path(save_path)
        response = self._send_command(f"buildroad {save_path.as_posix()} {unit_id}")
        return self._parse_improving_response(response)

    def found_city(self, save_path: Path, unit_id: int) -> dict:
        """
        Fonda una città con il Settler indicato (consuma l'unità).

        Returns:
            dict: {"success": True, "x", "y"} se fondata,
                  altrimenti {"success": False, "reason": ...}.
        """
        save_path = Path(save_path)
        response = self._send_command(f"foundcity {save_path.as_posix()} {unit_id}")
        if response.startswith("founded "):
            parts = response.split()
            return {"success": True, "x": int(parts[1]), "y": int(parts[2])}
        return {"success": False, "reason": response}

    def start_new_game(self, template_path: Path, dest_path: Path) -> None:
        """
        Copy template to create a new game save.

        Args:
            template_path: Source template save file.
            dest_path: Destination for the new save file.

        Raises:
            FileNotFoundError: If template_path doesn't exist.
        """
        template_path = Path(template_path)
        dest_path = Path(dest_path)
        if not template_path.exists():
            raise FileNotFoundError(
                f"Template non trovato: {template_path}\n"
                "Genera una partita manuale con Unciv e copiala in saves/template_game.json"
            )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(template_path, dest_path)

    def is_available(self) -> bool:
        """Check if Java and Unciv.jar are available."""
        try:
            result = subprocess.run(
                [self.java_path, "-version"],
                capture_output=True,
                timeout=5,
            )
            return result.returncode == 0 and self.jar_path.exists()
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def close(self) -> None:
        """Shut down the persistent JVM server process gracefully."""
        if self._process is not None and self._process.poll() is None:
            try:
                self._process.stdin.write("quit\n")
                self._process.stdin.flush()
                self._process.wait(timeout=5)
            except Exception:
                try:
                    self._process.terminate()
                except Exception:
                    pass
        self._process = None
