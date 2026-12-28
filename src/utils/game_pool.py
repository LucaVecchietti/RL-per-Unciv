"""Esecuzione di molte partite su più JVM."""

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Iterable, Iterator

from src.envs.decision_game import DecisionGame, EngineError
from src.utils.memory import free_memory_mb


def run_games(config: dict, seeds: Iterable[int], task: Callable[[DecisionGame, int], dict],
              workers: int) -> Iterator[tuple[int, dict]]:
    """
    Esegue `task(game, seed)` per ogni seed e restituisce (seed, risultato) appena pronto.

    Una partita fallita viene ritentata una volta su una JVM nuova, poi segnalata e saltata.
    Con `decision.memory` nel config, una partita comincia solo se ci sono almeno `min_free_mb` MB liberi oppure
    nessun'altra è in corso: chi aspetta chiude la propria JVM e ricontrolla ogni `wait` secondi.
    """
    limits = config.get("decision", {}).get("memory")
    local = threading.local()
    games: list[DecisionGame] = []
    lock = threading.Lock()
    stopping = threading.Event()
    playing = 0

    def enter() -> bool:
        """Aspetta il proprio turno se la memoria è poca; False se intanto l'esecuzione è finita."""
        nonlocal playing
        while not stopping.is_set():
            with lock:
                free = free_memory_mb() if limits and playing else None
                if free is None or free >= limits["min_free_mb"]:
                    playing += 1
                    return True
            local.game.close()
            stopping.wait(limits["wait"])
        return False

    def run(seed: int) -> tuple[int, dict]:
        nonlocal playing
        if not hasattr(local, "game"):
            local.game = DecisionGame.from_config(config)
            with lock:
                local.game.slot = len(games)
                games.append(local.game)
        if not enter():
            return seed, {"error": "interrotta"}
        try:
            for attempt in range(2):
                try:
                    return seed, task(local.game, seed)
                except EngineError as error:
                    local.game.close()
                    failure = str(error)
            return seed, {"error": failure}
        finally:
            with lock:
                playing -= 1

    pool = ThreadPoolExecutor(workers)
    try:
        # nessun riferimento ai future già consegnati: terrebbero in memoria tutte le partite finite
        for future in as_completed([pool.submit(run, seed) for seed in seeds]):
            seed, result = future.result()
            del future
            if "error" in result:
                print(f"partita {seed} saltata: {result['error'][:200]}", flush=True)
            else:
                yield seed, result
            del result
    finally:
        stopping.set()
        pool.shutdown(wait=False, cancel_futures=True)
        for game in games:
            game.close()
