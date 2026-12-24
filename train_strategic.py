"""Training PPO della modalità strategica: python train_strategic.py"""

import argparse
import time
from collections import Counter, deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.envs.strategic_env import StrategicEnv


class OutcomeCallback(BaseCallback):
    """Logga su TensorBoard esiti reali (media mobile) e frequenza delle strategie."""

    def __init__(self, strategies: list[str], window: int = 50) -> None:
        super().__init__()
        self._strategies = strategies
        self._games: deque[dict] = deque(maxlen=window)

    def _on_step(self) -> bool:
        """Raccoglie le partite finite."""
        self._games.extend(i for i in self.locals["infos"] if "outcome" in i)
        return True

    def _on_rollout_end(self) -> None:
        """Scrive le metriche a ogni rollout."""
        if not self._games:
            return
        for outcome in ("win", "loss", "ahead", "behind"):
            self.logger.record(f"game/{outcome}_rate", np.mean([g["outcome"] == outcome for g in self._games]))
        self.logger.record("game/score_share", np.mean([g["score_share"] for g in self._games]))
        self.logger.record("game/techs", np.mean([g["techs"] for g in self._games]))
        chosen = Counter(s for g in self._games for s in g["strategies"])
        for name in self._strategies:
            self.logger.record(f"strategy/{name}", chosen[name] / sum(chosen.values()))


class TimeLimitCallback(BaseCallback):
    """Ferma il training dopo un certo numero di minuti (il modello viene comunque salvato)."""

    def __init__(self, minutes: float) -> None:
        super().__init__()
        self._deadline = time.monotonic() + minutes * 60

    def _on_step(self) -> bool:
        """Restituisce False allo scadere del tempo."""
        return time.monotonic() < self._deadline


def make_env(config_path: str, rank: int) -> Callable[[], Monitor]:
    """Factory per SubprocVecEnv."""
    return lambda: Monitor(StrategicEnv(config_path, env_rank=rank, role="train"))


def train(config_path: str, resume: Optional[str] = None, timesteps: Optional[int] = None,
          minutes: Optional[float] = None) -> None:
    """Avvia o riprende il training strategico."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["strategic"]
    ppo = cfg["ppo"]
    save_dir = Path(cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    env = SubprocVecEnv([make_env(config_path, i) for i in range(ppo["n_envs"])], start_method="spawn")
    try:
        env.seed(0)
        if resume:
            model = PPO.load(resume, env=env, tensorboard_log=cfg["log_dir"], device="cpu")
        else:
            model = PPO("MlpPolicy", env, n_steps=ppo["n_steps"], batch_size=ppo["batch_size"],
                        learning_rate=ppo["learning_rate"], gamma=ppo["gamma"], ent_coef=ppo["ent_coef"],
                        seed=0, verbose=1, tensorboard_log=cfg["log_dir"], device="cpu")
        callback_list: list[BaseCallback] = [
            OutcomeCallback(list(cfg["strategies"])),
            CheckpointCallback(max(1, 2000 // ppo["n_envs"]), str(save_dir), "strategic"),
        ]
        if minutes:
            callback_list.append(TimeLimitCallback(minutes))
        model.learn(timesteps or ppo["total_timesteps"], callback=CallbackList(callback_list), reset_num_timesteps=not resume)
        model.save(save_dir / "strategic_final")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training strategico")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--resume", default=None, help="checkpoint .zip da cui riprendere")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--minutes", type=float, default=None, help="durata massima del training")
    args = parser.parse_args()
    train(args.config, args.resume, args.timesteps, args.minutes)
