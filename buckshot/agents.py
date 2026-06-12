"""Inference-time agents: pick an action for the current player of a GameState."""

from __future__ import annotations

import numpy as np
import torch

from .alphazero import mcts_policy
from .game import GameState
from .nets import PolicyValueNet, load_checkpoint


class RandomAgent:
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, game: GameState) -> int:
        return int(self.rng.choice(np.flatnonzero(game.legal_actions())))


class PolicyAgent:
    """Greedy action from a policy net (used for the PPO checkpoint)."""

    def __init__(self, net: PolicyValueNet, name: str = "policy", device: str = "cpu"):
        self.net, self.name, self.device = net, name, device

    @classmethod
    def from_checkpoint(cls, path: str, name: str = "policy", device: str = "cpu"):
        return cls(load_checkpoint(path, device), name=name, device=device)

    @torch.no_grad()
    def act(self, game: GameState) -> int:
        obs = torch.as_tensor(game.observe(), device=self.device).unsqueeze(0)
        mask = torch.as_tensor(game.legal_actions(), device=self.device).unsqueeze(0)
        logits, _ = self.net(obs, mask)
        return int(logits.argmax(dim=-1).item())


class MCTSAgent:
    """AlphaZero checkpoint + search at inference time."""

    def __init__(self, net: PolicyValueNet, sims: int = 150,
                 name: str = "alphazero", device: str = "cpu"):
        self.net, self.sims, self.name, self.device = net, sims, name, device

    @classmethod
    def from_checkpoint(cls, path: str, sims: int = 150,
                        name: str = "alphazero", device: str = "cpu"):
        return cls(load_checkpoint(path, device), sims=sims, name=name, device=device)

    def act(self, game: GameState) -> int:
        return mcts_policy(self.net, game, self.sims, device=self.device)


def play_match(agent_a, agent_b, n_games: int = 200, seed: int = 0) -> dict:
    """Head-to-head winrates with alternating seats."""
    import random

    rng = random.Random(seed)
    wins = [0, 0]
    draws = 0
    for k in range(n_games):
        from .game import new_game

        g = new_game(rng.randrange(2**31))
        seat_of_a = k % 2
        agents = {seat_of_a: agent_a, 1 - seat_of_a: agent_b}
        while not g.done:
            g.step(agents[g.turn].act(g))
        if g.winner < 0:
            draws += 1
        elif g.winner == seat_of_a:
            wins[0] += 1
        else:
            wins[1] += 1
    return {agent_a.name: wins[0] / n_games, agent_b.name: wins[1] / n_games,
            "draws": draws / n_games}
