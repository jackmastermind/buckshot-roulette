"""Head-to-head evaluation between agents.

    python -m buckshot.arena ppo alphazero --games 200
    python -m buckshot.arena alphazero random
"""

from __future__ import annotations

import argparse

from .agents import MCTSAgent, PolicyAgent, RandomAgent, play_match


def make_agent(kind: str, sims: int):
    if kind == "random":
        return RandomAgent(seed=0)
    if kind == "ppo":
        return PolicyAgent.from_checkpoint("checkpoints/ppo.pt", name="ppo")
    if kind == "alphazero":
        return MCTSAgent.from_checkpoint("checkpoints/az.pt", sims=sims, name="alphazero")
    if kind == "alphazero-raw":  # AZ net without search
        return PolicyAgent.from_checkpoint("checkpoints/az.pt", name="alphazero-raw")
    raise SystemExit(f"unknown agent '{kind}'")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a", choices=["random", "ppo", "alphazero", "alphazero-raw"])
    ap.add_argument("b", choices=["random", "ppo", "alphazero", "alphazero-raw"])
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--sims", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    result = play_match(
        make_agent(args.a, args.sims), make_agent(args.b, args.sims),
        n_games=args.games, seed=args.seed,
    )
    for k, v in result.items():
        print(f"{k:>16}: {v:.3f}")


if __name__ == "__main__":
    main()
