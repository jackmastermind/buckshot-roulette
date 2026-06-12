"""AlphaZero-style training for Buckshot Roulette.

A PUCT-MCTS guided by a policy/value net generates self-play games; the
net is trained to match MCTS visit distributions (policy) and game
outcomes (value).

Two adaptations for this game:

- Stochasticity. Firing an unknown shell, reloading, and item deals are
  chance events. Edges in the tree are (action, outcome): traversing an
  edge re-samples the transition and the child is looked up by a
  fingerprint of the resulting state, so edge statistics average over
  outcomes (sampled chance nodes).
- Hidden information. The magnifier gives private knowledge. Network
  inputs always come from `GameState.observe(player)`, which hides the
  other player's peeks, while tree dynamics use the true sampled shell -
  i.e. each simulation is a determinization consistent with play so far.

For throughput, many self-play games run in lockstep and their MCTS leaf
evaluations are batched into single network calls.

Usage:
    python -m buckshot.alphazero                      # full run (~12 min on A40)
    python -m buckshot.alphazero --iters 2 --games 8 --sims 16  # smoke test
    python -m buckshot.alphazero --wandb
"""

from __future__ import annotations

import argparse
import os
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from .game import N_ACTIONS, GameState, new_game
from .nets import PolicyValueNet, save_checkpoint

C_PUCT = 1.5
DIRICHLET_ALPHA = 0.6
DIRICHLET_EPS = 0.25


def fingerprint(s: GameState) -> tuple:
    return (
        s.hp[0], s.hp[1], tuple(s.items[0]), tuple(s.items[1]), s.turn,
        s.live, s.blank, s.known_shell, s.known_to, s.sawed,
        s.cuffed[0], s.cuffed[1], s.round_no, s.done, s.winner,
    )


def terminal_value_p0(s: GameState) -> float:
    if s.winner == 0:
        return 1.0
    if s.winner == 1:
        return -1.0
    return 0.0


class Node:
    __slots__ = ("state", "player", "legal", "P", "N", "W", "children", "expanded")

    def __init__(self, state: GameState):
        self.state = state
        self.player = state.turn
        self.legal = state.legal_actions()
        self.P = None  # priors, set on expansion
        self.N = np.zeros(N_ACTIONS, dtype=np.int32)
        self.W = np.zeros(N_ACTIONS, dtype=np.float64)  # for self.player
        self.children: dict[tuple, "Node"] = {}  # keyed by (action, outcome fp)
        self.expanded = False

    def expand(self, priors: np.ndarray, root_noise_rng=None):
        p = priors * self.legal
        total = p.sum()
        self.P = p / total if total > 0 else self.legal / self.legal.sum()
        if root_noise_rng is not None:
            idx = np.flatnonzero(self.legal)
            noise = root_noise_rng.dirichlet([DIRICHLET_ALPHA] * len(idx))
            self.P[idx] = (1 - DIRICHLET_EPS) * self.P[idx] + DIRICHLET_EPS * noise
        self.expanded = True

    def select_action(self) -> int:
        sqrt_total = np.sqrt(self.N.sum() + 1)
        q = np.where(self.N > 0, self.W / np.maximum(self.N, 1), 0.0)
        u = C_PUCT * self.P * sqrt_total / (1 + self.N)
        scores = np.where(self.legal, q + u, -np.inf)
        return int(np.argmax(scores))

    def child_for(self, action: int) -> "Node":
        """Sample the (possibly stochastic) transition for `action`."""
        nxt = self.state.clone()
        nxt.step(action)
        key = (action, fingerprint(nxt))
        child = self.children.get(key)
        if child is None:
            child = Node(nxt)
            self.children[key] = child
        return child


def run_selection(root: Node):
    """Walk from root to an unexpanded or terminal node.
    Returns (path of (node, action), leaf)."""
    path, node = [], root
    while node.expanded and not node.state.done:
        a = node.select_action()
        path.append((node, a))
        node = node.child_for(a)
    return path, node


def backup(path, v_p0: float):
    for node, a in path:
        node.N[a] += 1
        node.W[a] += v_p0 if node.player == 0 else -v_p0


# ----------------------------------------------------------------------
class SelfPlayGame:
    def __init__(self, seed: int):
        self.state = new_game(seed)
        self.root: Node | None = None
        self.sims = 0
        self.move_count = 0
        self.history: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        self.pending: tuple | None = None  # path waiting for a leaf eval


class SelfPlay:
    """Runs `n_games` MCTS self-play games in lockstep with batched evals."""

    def __init__(self, net, device, n_games, sims, temp_moves, rng: random.Random):
        self.net = net
        self.device = device
        self.sims = sims
        self.temp_moves = temp_moves
        self.rng = rng
        self.np_rng = np.random.default_rng(rng.randrange(2**31))
        self.games = [SelfPlayGame(rng.randrange(2**31)) for _ in range(n_games)]

    def collect(self, n_samples: int):
        """Run self-play until n_samples training samples are produced.
        Returns (samples, stats); each sample is (obs, pi, mask, z)."""
        out, ep_lens, n_eps = [], [], 0
        while len(out) < n_samples:
            # one simulation step for every game, batching leaf evals
            eval_games = []
            for g in self.games:
                if g.root is None:
                    g.root = Node(g.state.clone())
                path, leaf = run_selection(g.root)
                if leaf.state.done:
                    backup(path, terminal_value_p0(leaf.state))
                    g.sims += 1
                else:
                    g.pending = (path, leaf)
                    eval_games.append(g)

            if eval_games:
                obs = np.stack(
                    [g.pending[1].state.observe() for g in eval_games]
                )
                mask = np.stack([g.pending[1].legal for g in eval_games])
                with torch.no_grad():
                    logits, values = self.net(
                        torch.as_tensor(obs, device=self.device),
                        torch.as_tensor(mask, device=self.device),
                    )
                    priors = torch.softmax(logits, dim=-1).cpu().numpy()
                values = values.cpu().numpy()
                for i, g in enumerate(eval_games):
                    path, leaf = g.pending
                    g.pending = None
                    noise = self.np_rng if leaf is g.root else None
                    leaf.expand(priors[i], root_noise_rng=noise)
                    v_p0 = values[i] if leaf.player == 0 else -values[i]
                    backup(path, float(v_p0))
                    g.sims += 1

            # play a move in games that finished their simulations
            for gi, g in enumerate(self.games):
                if g.sims < self.sims:
                    continue
                visits = g.root.N.astype(np.float64)
                pi = visits / visits.sum()
                g.history.append(
                    (g.state.observe(), pi, g.root.legal.copy(), g.state.turn)
                )
                if g.move_count < self.temp_moves:
                    a = int(self.np_rng.choice(N_ACTIONS, p=pi))
                else:
                    a = int(np.argmax(visits))
                g.state.step(a)
                g.move_count += 1
                g.root, g.sims = None, 0
                if g.state.done:
                    z_p0 = terminal_value_p0(g.state)
                    for obs, pi_t, mask, player in g.history:
                        z = z_p0 if player == 0 else -z_p0
                        out.append((obs, pi_t, mask, z))
                    ep_lens.append(g.move_count)
                    n_eps += 1
                    self.games[gi] = SelfPlayGame(self.rng.randrange(2**31))
        stats = {"episodes": n_eps, "ep_len_mean": float(np.mean(ep_lens)) if ep_lens else 0.0}
        return out, stats


# ----------------------------------------------------------------------
def train_step(net, opt, buffer, batch_size, device, rng: np.random.Generator):
    idx = rng.integers(len(buffer), size=batch_size)
    obs = torch.as_tensor(np.stack([buffer[i][0] for i in idx]), device=device)
    pi = torch.as_tensor(np.stack([buffer[i][1] for i in idx]), dtype=torch.float32, device=device)
    mask = torch.as_tensor(np.stack([buffer[i][2] for i in idx]), device=device)
    z = torch.as_tensor(np.array([buffer[i][3] for i in idx]), dtype=torch.float32, device=device)
    logits, v = net(obs, mask)
    policy_loss = -(pi * F.log_softmax(logits, dim=-1)).sum(-1).mean()
    value_loss = F.mse_loss(v, z)
    loss = policy_loss + value_loss
    opt.zero_grad()
    loss.backward()
    opt.step()
    return policy_loss.item(), value_loss.item()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--games", type=int, default=128, help="lockstep self-play games")
    ap.add_argument("--sims", type=int, default=64, help="MCTS simulations per move")
    ap.add_argument("--samples-per-iter", type=int, default=3000)
    ap.add_argument("--train-steps", type=int, default=150, help="SGD steps per iter")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--buffer", type=int, default=60000)
    ap.add_argument("--temp-moves", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--out", default="checkpoints/az.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    args = ap.parse_args()

    run = None
    if args.wandb:
        import wandb

        run = wandb.init(project="buckshot-roulette", name="alphazero", config=vars(args))

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    device = args.device
    net = PolicyValueNet(hidden=args.hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sp = SelfPlay(net, device, args.games, args.sims, args.temp_moves, rng)
    buffer: deque = deque(maxlen=args.buffer)

    from .ppo import evaluate_vs_random  # same greedy-policy eval

    t0 = time.time()
    total = 0
    for it in range(1, args.iters + 1):
        net.eval()
        samples, stats = sp.collect(args.samples_per_iter)
        buffer.extend(samples)
        total += len(samples)
        net.train()
        pl = vl = 0.0
        for _ in range(args.train_steps):
            pl, vl = train_step(net, opt, buffer, args.batch_size, device, np_rng)
        net.eval()
        log = {"samples": total, "ep_len": stats["ep_len_mean"],
               "loss/policy": pl, "loss/value": vl}
        if it % args.eval_every == 0 or it == args.iters:
            log["winrate_vs_random"] = evaluate_vs_random(net, device)
        if run:
            run.log(log, step=total)
        wr = log.get("winrate_vs_random")
        print(
            f"iter {it:3d} | samples {total:>8,} | ep_len {log['ep_len']:5.1f} | "
            f"p_loss {pl:.3f} | v_loss {vl:.3f}"
            + (f" | winrate vs random {wr:.3f}" if wr is not None else "")
            + f" | {time.time() - t0:6.1f}s"
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_checkpoint(net, args.out, meta={"algo": "alphazero", "samples": total})
    print(f"saved {args.out}")
    if run:
        run.finish()


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------
def mcts_policy(net, state: GameState, sims: int, device="cpu",
                rng: np.random.Generator | None = None) -> int:
    """Standalone MCTS move selection for inference (used by the web app)."""
    root = Node(state.clone())
    pending_eval = []
    for _ in range(sims):
        path, leaf = run_selection(root)
        if leaf.state.done:
            backup(path, terminal_value_p0(leaf.state))
            continue
        with torch.no_grad():
            obs = torch.as_tensor(leaf.state.observe(), device=device).unsqueeze(0)
            mask = torch.as_tensor(leaf.legal, device=device).unsqueeze(0)
            logits, value = net(obs, mask)
            priors = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        leaf.expand(priors)
        v = float(value.item())
        v_p0 = v if leaf.player == 0 else -v
        backup(path, v_p0)
    return int(np.argmax(np.where(root.legal, root.N, -1)))
