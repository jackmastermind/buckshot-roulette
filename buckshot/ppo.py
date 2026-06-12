"""Model-free self-play PPO for Buckshot Roulette.

A single policy/value network plays both seats. Rollouts are collected
from many games in parallel; every decision is recorded under the acting
player, and when a game ends each player's stream gets a terminal reward
of +1 / -1 / 0 (win / loss / draw). GAE is computed per (game, player)
stream, then a standard clipped PPO update with action masking is run.

Usage:
    python -m buckshot.ppo                       # full run (~10 min on A40)
    python -m buckshot.ppo --iters 5 --envs 16   # smoke test
    python -m buckshot.ppo --wandb               # log to Weights & Biases
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from .game import N_ACTIONS, OBS_DIM, GameState, new_game
from .nets import PolicyValueNet, save_checkpoint


# ----------------------------------------------------------------------
def collect_rollout(net, envs: list[GameState], device, target_steps: int, rng):
    """Play complete self-play games until at least target_steps decisions
    are collected. Returns flat tensors (obs, mask, action, logp, value,
    advantage, return) plus episode stats."""
    # per-env, per-player open trajectories
    traj = [[[], []] for _ in envs]  # traj[e][p] = list of step dicts
    out_obs, out_mask, out_act, out_logp, out_val, out_adv, out_ret = (
        [], [], [], [], [], [], [],
    )
    ep_lens, ep_winner = [], []
    steps = 0
    active = list(range(len(envs)))

    def finalize(e: int, winner: int):
        for p in range(2):
            t = traj[e][p]
            if not t:
                continue
            z = 0.0 if winner < 0 else (1.0 if winner == p else -1.0)
            gamma, lam = 0.99, 0.95
            adv = 0.0
            for i in reversed(range(len(t))):
                r = z if i == len(t) - 1 else 0.0
                next_v = 0.0 if i == len(t) - 1 else t[i + 1]["v"]
                delta = r + gamma * next_v - t[i]["v"]
                adv = delta + gamma * lam * adv
                t[i]["adv"] = adv
            for s in t:
                out_obs.append(s["obs"])
                out_mask.append(s["mask"])
                out_act.append(s["a"])
                out_logp.append(s["logp"])
                out_val.append(s["v"])
                out_adv.append(s["adv"])
                out_ret.append(s["adv"] + s["v"])
            traj[e][p] = []

    while active:
        obs_np = np.stack([envs[e].observe() for e in active])
        mask_np = np.stack([envs[e].legal_actions() for e in active])
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_np, device=device)
            mask_t = torch.as_tensor(mask_np, device=device)
            logits, values = net(obs_t, mask_t)
            dist = Categorical(logits=logits)
            actions = dist.sample()
            logps = dist.log_prob(actions)
        actions_np = actions.cpu().numpy()
        logps_np = logps.cpu().numpy()
        values_np = values.cpu().numpy()

        still_active = []
        for i, e in enumerate(active):
            g = envs[e]
            p = g.turn
            traj[e][p].append(
                {
                    "obs": obs_np[i],
                    "mask": mask_np[i],
                    "a": int(actions_np[i]),
                    "logp": float(logps_np[i]),
                    "v": float(values_np[i]),
                }
            )
            g.step(int(actions_np[i]))
            steps += 1
            if g.done:
                ep_lens.append(sum(len(traj[e][q]) for q in range(2)))
                ep_winner.append(g.winner)
                finalize(e, g.winner)
                if steps < target_steps:
                    envs[e] = new_game(rng.randrange(2**31))
                    still_active.append(e)
            else:
                still_active.append(e)
        active = still_active

    # all envs finished their games; restock for next iteration
    for e in range(len(envs)):
        envs[e] = new_game(rng.randrange(2**31))

    to_t = lambda x, dt: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
    batch = {
        "obs": to_t(out_obs, torch.float32),
        "mask": torch.as_tensor(np.asarray(out_mask), device=device),
        "act": to_t(out_act, torch.long),
        "logp": to_t(out_logp, torch.float32),
        "val": to_t(out_val, torch.float32),
        "adv": to_t(out_adv, torch.float32),
        "ret": to_t(out_ret, torch.float32),
    }
    stats = {"episodes": len(ep_lens), "ep_len_mean": float(np.mean(ep_lens))}
    return batch, stats


def ppo_update(net, opt, batch, *, epochs=4, minibatch=4096, clip=0.2,
               vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5):
    n = batch["obs"].shape[0]
    adv = batch["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    metrics = {}
    for _ in range(epochs):
        perm = torch.randperm(n, device=batch["obs"].device)
        for start in range(0, n, minibatch):
            idx = perm[start : start + minibatch]
            logits, values = net(batch["obs"][idx], batch["mask"][idx])
            dist = Categorical(logits=logits)
            logp = dist.log_prob(batch["act"][idx])
            ratio = torch.exp(logp - batch["logp"][idx])
            a = adv[idx]
            pg = -torch.min(
                ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a
            ).mean()
            v_loss = F.mse_loss(values, batch["ret"][idx])
            ent = dist.entropy().mean()
            loss = pg + vf_coef * v_loss - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            opt.step()
            metrics = {
                "loss/policy": pg.item(),
                "loss/value": v_loss.item(),
                "loss/entropy": ent.item(),
            }
    return metrics


# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate_vs_random(net, device, n_games=200, seed=123) -> float:
    """Winrate of the greedy policy (seat alternates) vs a random player."""
    rng = np.random.default_rng(seed)
    wins = draws = 0
    for k in range(n_games):
        g = new_game(int(rng.integers(2**31)))
        net_seat = k % 2
        while not g.done:
            if g.turn == net_seat:
                obs = torch.as_tensor(g.observe(), device=device).unsqueeze(0)
                mask = torch.as_tensor(g.legal_actions(), device=device).unsqueeze(0)
                logits, _ = net(obs, mask)
                a = int(logits.argmax(dim=-1).item())
            else:
                a = int(rng.choice(np.flatnonzero(g.legal_actions())))
            g.step(a)
        if g.winner == net_seat:
            wins += 1
        elif g.winner < 0:
            draws += 1
    return wins / n_games


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--steps-per-iter", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--out", default="checkpoints/ppo.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    args = ap.parse_args()

    run = None
    if args.wandb:
        import wandb

        run = wandb.init(project="buckshot-roulette", name="ppo", config=vars(args))

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    py_rng = __import__("random").Random(args.seed)
    device = args.device
    net = PolicyValueNet(hidden=args.hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    envs = [new_game(py_rng.randrange(2**31)) for _ in range(args.envs)]

    t0 = time.time()
    total_steps = 0
    for it in range(1, args.iters + 1):
        batch, stats = collect_rollout(net, envs, device, args.steps_per_iter, py_rng)
        total_steps += batch["obs"].shape[0]
        metrics = ppo_update(net, opt, batch)
        log = {
            "steps": total_steps,
            "episodes": stats["episodes"],
            "ep_len": stats["ep_len_mean"],
            **metrics,
        }
        if it % args.eval_every == 0 or it == args.iters:
            log["winrate_vs_random"] = evaluate_vs_random(net, device)
        if run:
            run.log(log, step=total_steps)
        if it % 10 == 0 or "winrate_vs_random" in log:
            wr = log.get("winrate_vs_random")
            print(
                f"iter {it:4d} | steps {total_steps:>9,} | "
                f"ep_len {log['ep_len']:5.1f} | ent {log['loss/entropy']:.3f}"
                + (f" | winrate vs random {wr:.3f}" if wr is not None else "")
                + f" | {time.time() - t0:6.1f}s"
            )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_checkpoint(net, args.out, meta={"algo": "ppo", "steps": total_steps})
    print(f"saved {args.out}")
    if run:
        run.finish()


if __name__ == "__main__":
    main()
