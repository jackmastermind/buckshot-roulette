"""Gymnasium wrapper for Buckshot Roulette.

`BuckshotEnv` presents the game as a single-agent environment: the agent
plays seat 0 and a pluggable opponent policy plays seat 1. Opponent moves
are resolved inside `step`, so from the agent's point of view it is
always its own turn. Self-play training (ppo.py, alphazero.py) drives
`GameState` directly instead, but this wrapper gives a standard API for
evaluation and quick experiments.
"""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .game import N_ACTIONS, OBS_DIM, GameState, new_game

OpponentPolicy = Callable[[GameState], int]


def random_opponent(rng: np.random.Generator) -> OpponentPolicy:
    def policy(game: GameState) -> int:
        legal = np.flatnonzero(game.legal_actions())
        return int(rng.choice(legal))

    return policy


class BuckshotEnv(gym.Env):
    """Single-agent view of the 2-player game (agent is player 0)."""

    metadata = {"render_modes": []}

    def __init__(self, opponent: OpponentPolicy | None = None, seed: int | None = None):
        super().__init__()
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self._np_rng = np.random.default_rng(seed)
        self.opponent = opponent or random_opponent(self._np_rng)
        self._seed = seed
        self.game: GameState | None = None

    def _resolve_opponent(self):
        while not self.game.done and self.game.turn == 1:
            self.game.step(self.opponent(self.game))

    def _info(self) -> dict:
        return {"action_mask": self.game.legal_actions()}

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
        self.game = new_game(self._seed)
        self._seed = None  # only the first reset after an explicit seed is fixed
        if self.game.turn == 1:
            self._resolve_opponent()
        return self.game.observe(0), self._info()

    def step(self, action: int):
        assert self.game is not None and not self.game.done
        self.game.step(int(action))
        self._resolve_opponent()
        done = self.game.done
        reward = 0.0
        if done:
            reward = 1.0 if self.game.winner == 0 else (-1.0 if self.game.winner == 1 else 0.0)
        return self.game.observe(0), reward, done, False, self._info()
