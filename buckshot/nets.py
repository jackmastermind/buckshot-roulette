"""Shared policy/value network used by both PPO and AlphaZero."""

from __future__ import annotations

import torch
import torch.nn as nn

from .game import N_ACTIONS, OBS_DIM


class PolicyValueNet(nn.Module):
    def __init__(self, hidden: int = 128, depth: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        d = OBS_DIM
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.policy_head = nn.Linear(hidden, N_ACTIONS)
        self.value_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        """Returns (masked policy logits, value in [-1, 1])."""
        h = self.body(obs)
        logits = self.policy_head(h)
        logits = logits.masked_fill(~mask, -1e9)
        value = torch.tanh(self.value_head(h)).squeeze(-1)
        return logits, value


def save_checkpoint(net: PolicyValueNet, path: str, meta: dict | None = None):
    torch.save(
        {
            "state_dict": net.state_dict(),
            "hidden": net.policy_head.in_features,
            "depth": sum(1 for m in net.body if isinstance(m, nn.Linear)),
            "meta": meta or {},
        },
        path,
    )


def load_checkpoint(path: str, device: str = "cpu") -> PolicyValueNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    net = PolicyValueNet(hidden=ckpt["hidden"], depth=ckpt["depth"])
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval()
    return net
