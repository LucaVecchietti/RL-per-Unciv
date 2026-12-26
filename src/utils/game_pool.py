"""Esecuzione di molte partite su più JVM."""

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Iterable, Iterator

from src.envs.decision_game import DecisionGame, EngineError


def run_games(config: dict, seeds: Iterable[int], task: Callable[[DecisionGame, int], dict],
              workers: int) -> Iterator[tuple[int, dict]]:
    """
    Esegue `task(game, seed)` per ogni seed e restituisce (seed, risultato) appena pronto.

    Una partita fallita viene ritentata una volta su una JVM nuova, poi segnalata e saltata.
    """
    local = threading.local()
    games: list[DecisionGame] = []
    lock = threading.Lock()

    def run(seed: int) -> tuple[int, dict]:
        if not hasattr(local, "game"):
            local.game = DecisionGame.from_config(config)
            with lock:
                local.game.slot = len(games)
                games.append(local.game)
        for attempt in range(2):
            try:
                return seed, task(local.game, seed)
            except EngineError as error:
                local.game.close()
                failure = str(error)
        return seed, {"error": failure}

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
        pool.shutdown(wait=False, cancel_futures=True)
        for game in games:
            game.close()
