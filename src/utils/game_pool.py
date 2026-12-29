"""Esecuzione di molte partite su più JVM, nello stesso processo o in uno per partita."""

import multiprocessing
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Iterator, Optional

from src.envs.decision_game import DecisionGame, EngineError
from src.utils.memory import free_memory_mb

Task = Callable[[DecisionGame, int], dict]


class _Entrance:
    """
    Fa cominciare una partita solo se ci sono almeno `min_free_mb` MB liberi oppure nessun'altra è in corso.

    `lock`, `playing` (con `.value`) e `stopping` possono essere di `threading` o di `multiprocessing`.
    """

    def __init__(self, limits: Optional[dict], lock: Any, playing: Any, stopping: Any) -> None:
        self._limits, self._lock, self._playing, self._stopping = limits, lock, playing, stopping

    def enter(self, game: DecisionGame) -> bool:
        """Aspetta il proprio turno, a JVM chiusa, se la memoria è poca; False se intanto l'esecuzione è finita."""
        while not self._stopping.is_set():
            with self._lock:
                free = free_memory_mb() if self._limits and self._playing.value else None
                if free is None or free >= self._limits["min_free_mb"]:
                    self._playing.value += 1
                    return True
            game.close()
            self._stopping.wait(self._limits["wait"])
        return False

    def leave(self) -> None:
        """La partita è finita."""
        with self._lock:
            self._playing.value -= 1


def _play(task: Task, game: DecisionGame, seed: int, entrance: _Entrance) -> dict:
    """Una partita, ritentata una volta su una JVM nuova; {"error": ...} se non riesce."""
    if not entrance.enter(game):
        return {"error": "interrotta"}
    try:
        for _ in range(2):
            try:
                return task(game, seed)
            except EngineError as error:
                game.close()
                failure = str(error)
        return {"error": failure}
    finally:
        entrance.leave()


def _limits(config: dict) -> Optional[dict]:
    return config.get("decision", {}).get("memory")


def _report(seed: int, result: dict) -> bool:
    """True se la partita è riuscita; altrimenti la segnala."""
    if "error" in result:
        print(f"partita {seed} saltata: {result['error'][:200]}", flush=True)
        return False
    return True


def run_games(config: dict, seeds: Iterable[int], task: Task, workers: int) -> Iterator[tuple[int, dict]]:
    """
    Esegue `task(game, seed)` per ogni seed e restituisce (seed, risultato) appena pronto.

    Una partita fallita viene ritentata una volta su una JVM nuova, poi segnalata e saltata.
    Con `decision.memory` nel config, con poca memoria libera si gioca una partita alla volta: chi aspetta chiude la
    propria JVM e ricontrolla ogni `wait` secondi.
    """
    local = threading.local()
    games: list[DecisionGame] = []
    lock = threading.Lock()
    stopping = threading.Event()
    entrance = _Entrance(_limits(config), threading.Lock(), SimpleNamespace(value=0), stopping)

    def run(seed: int) -> tuple[int, dict]:
        if not hasattr(local, "game"):
            local.game = DecisionGame.from_config(config)
            with lock:
                local.game.slot = len(games)
                games.append(local.game)
        return seed, _play(task, local.game, seed, entrance)

    pool = ThreadPoolExecutor(workers)
    try:
        # nessun riferimento ai future già consegnati: terrebbero in memoria tutte le partite finite
        for future in as_completed([pool.submit(run, seed) for seed in seeds]):
            seed, result = future.result()
            del future
            if _report(seed, result):
                yield seed, result
            del result
    finally:
        stopping.set()
        pool.shutdown(wait=False, cancel_futures=True)
        for game in games:
            game.close()


def _work(config: dict, setup: Callable[[dict, Any], Task], payload: Any, slot: int, jobs: Any, results: Any,
          lock: Any, playing: Any, stopping: Any) -> None:
    """Un processo: gioca finché ci sono seed, e smette se il processo principale non c'è più."""
    game = DecisionGame.from_config(config)
    game.slot = slot
    try:
        task = setup(config, payload)
        entrance = _Entrance(_limits(config), lock, playing, stopping)
        while not stopping.is_set() and multiprocessing.parent_process().is_alive():
            try:
                seed = jobs.get(timeout=1)
            except queue.Empty:
                continue
            if seed is None:
                return
            results.put((seed, _play(task, game, seed, entrance)))
    finally:
        game.close()


def run_games_apart(config: dict, seeds: Iterable[int], setup: Callable[[dict, Any], Task], payload: Any,
                    workers: int) -> Iterator[tuple[int, dict]]:
    """
    Come `run_games`, ma ogni partita in corso ha il suo processo: le reti non si contendono un solo interprete.

    Args:
        setup: funzione di primo livello di un modulo; riceve (config, payload) nel nuovo processo e restituisce il compito.
        payload: ciò che serve a `setup`; deve potersi copiare con pickle.
    """
    seeds = list(seeds)
    context = multiprocessing.get_context("spawn")
    jobs, results, stopping = context.Queue(), context.Queue(), context.Event()
    lock, playing = context.Lock(), context.Value("i", 0, lock=False)
    count = min(workers, len(seeds))
    for job in [*seeds, *[None] * count]:
        jobs.put(job)
    processes = [context.Process(target=_work, args=(config, setup, payload, slot, jobs, results, lock, playing, stopping), daemon=True)
                 for slot in range(count)]
    missing = len(seeds)
    try:
        for process in processes:
            process.start()
        while missing:
            try:
                seed, result = results.get(timeout=5)
            except queue.Empty:
                broken = [process.exitcode for process in processes if process.exitcode]
                if broken:
                    raise RuntimeError(f"un processo delle partite si è interrotto (codice {broken[0]})")
                continue
            missing -= 1
            if _report(seed, result):
                yield seed, result
            del result
    finally:
        stopping.set()
        for process in processes:
            if process.pid:
                if missing:  # interrotti a metà: non si aspetta la fine delle partite; senza il processo la JVM si chiude da sé
                    process.terminate()
                process.join(10)
