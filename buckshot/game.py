"""Core 2-player Buckshot Roulette game engine.

Rules (faithful simplification of the video game, made symmetric):

- Both players start with MAX_HP charges. The shotgun is loaded with a
  random mix of live and blank shells; the *counts* are public, the
  *order* is hidden.
- On your turn you either fire the shotgun or use an item (items do not
  end your turn).
  * Shoot opponent: live -> they take damage, blank -> nothing. Either
    way the turn passes.
  * Shoot self: blank -> you keep the turn, live -> you take damage and
    the turn passes.
- When the shotgun is empty it is reloaded with fresh shells and each
  player is dealt fresh items.
- Items: MAGNIFIER peeks at the chambered shell (private knowledge),
  CIGARETTES heal 1 HP, BEER ejects the chambered shell (publicly
  revealed), HANDSAW doubles the next shot's damage, HANDCUFFS make the
  opponent skip their next turn.
- First player to reduce the opponent to 0 HP wins.

Implementation note: shells are drawn lazily. Instead of committing to a
hidden order up front we track (live_remaining, blank_remaining) and draw
hypergeometrically at fire time - an equivalent distribution that lets
search algorithms treat shell reveals as explicit chance events.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

MAX_HP = 4
MAX_ITEM_COUNT = 2  # per item type
ITEMS_PER_ROUND = 2
MIN_SHELLS, MAX_SHELLS = 2, 8
MAX_ROUNDS = 12  # safety cap; episode is a draw beyond this

MAGNIFIER, CIGARETTES, BEER, HANDSAW, HANDCUFFS = range(5)
ITEM_NAMES = ["magnifier", "cigarettes", "beer", "handsaw", "handcuffs"]
N_ITEMS = 5

# Actions
A_SHOOT_OPP = 0
A_SHOOT_SELF = 1
A_USE_ITEM = 2  # actions 2..6 use item (action - 2)
N_ACTIONS = 2 + N_ITEMS
ACTION_NAMES = ["shoot_opponent", "shoot_self"] + [f"use_{n}" for n in ITEM_NAMES]

OBS_DIM = 21


@dataclass
class GameState:
    rng: random.Random = field(default_factory=random.Random)
    hp: list[int] = field(default_factory=lambda: [MAX_HP, MAX_HP])
    items: list[list[int]] = field(
        default_factory=lambda: [[0] * N_ITEMS, [0] * N_ITEMS]
    )
    turn: int = 0  # whose turn it is (0 or 1)
    live: int = 0  # live shells remaining
    blank: int = 0  # blank shells remaining
    # Chambered-shell knowledge: -1 unknown, 0 blank, 1 live; known_to is
    # the player index that peeked (2 = both, from a public reveal).
    known_shell: int = -1
    known_to: int = -1
    sawed: bool = False
    cuffed: list[bool] = field(default_factory=lambda: [False, False])
    round_no: int = 0
    done: bool = False
    winner: int = -1  # -1 while running or on draw

    def __post_init__(self):
        if self.live == 0 and self.blank == 0 and not self.done:
            self._reload()

    # ------------------------------------------------------------------
    def clone(self) -> "GameState":
        g = GameState.__new__(GameState)
        g.rng = self.rng  # search clones share the rng; that's fine
        g.hp = list(self.hp)
        g.items = [list(self.items[0]), list(self.items[1])]
        g.turn = self.turn
        g.live = self.live
        g.blank = self.blank
        g.known_shell = self.known_shell
        g.known_to = self.known_to
        g.sawed = self.sawed
        g.cuffed = list(self.cuffed)
        g.round_no = self.round_no
        g.done = self.done
        g.winner = self.winner
        return g

    # ------------------------------------------------------------------
    def _reload(self) -> dict:
        self.round_no += 1
        if self.round_no > MAX_ROUNDS:
            self.done = True
            self.winner = -1
            return {"event": "draw"}
        n = self.rng.randint(MIN_SHELLS, MAX_SHELLS)
        self.live = self.rng.randint(1, n - 1)
        self.blank = n - self.live
        self.known_shell = -1
        self.known_to = -1
        self.sawed = False
        self.cuffed = [False, False]
        for p in range(2):
            for _ in range(ITEMS_PER_ROUND):
                it = self.rng.randrange(N_ITEMS)
                if self.items[p][it] < MAX_ITEM_COUNT:
                    self.items[p][it] += 1
        return {"event": "reload", "live": self.live, "blank": self.blank}

    def _draw_shell(self) -> int:
        """Consume the chambered shell. Returns 1 (live) or 0 (blank)."""
        if self.known_shell >= 0:
            shell = self.known_shell
        else:
            shell = 1 if self.rng.random() < self.live / (self.live + self.blank) else 0
        if shell == 1:
            self.live -= 1
        else:
            self.blank -= 1
        self.known_shell = -1
        self.known_to = -1
        return shell

    def _pass_turn(self):
        other = 1 - self.turn
        if self.cuffed[other]:
            self.cuffed[other] = False  # they skip; turn stays with us
        else:
            self.turn = other

    def _after_shot(self, events: list[dict]):
        """Check for game end / reload after a shell was consumed."""
        if self.hp[0] <= 0 or self.hp[1] <= 0:
            self.done = True
            self.winner = 0 if self.hp[1] <= 0 else 1
            events.append({"event": "game_over", "winner": self.winner})
        elif self.live + self.blank == 0:
            events.append(self._reload())

    # ------------------------------------------------------------------
    def legal_actions(self) -> np.ndarray:
        mask = np.zeros(N_ACTIONS, dtype=bool)
        if self.done:
            return mask
        mask[A_SHOOT_OPP] = True
        mask[A_SHOOT_SELF] = True
        p, items = self.turn, self.items[self.turn]
        knows_shell = self.known_shell >= 0 and self.known_to in (p, 2)
        mask[A_USE_ITEM + MAGNIFIER] = items[MAGNIFIER] > 0 and not knows_shell
        mask[A_USE_ITEM + CIGARETTES] = items[CIGARETTES] > 0 and self.hp[p] < MAX_HP
        mask[A_USE_ITEM + BEER] = items[BEER] > 0
        mask[A_USE_ITEM + HANDSAW] = items[HANDSAW] > 0 and not self.sawed
        mask[A_USE_ITEM + HANDCUFFS] = items[HANDCUFFS] > 0 and not self.cuffed[1 - p]
        return mask

    def step(self, action: int) -> list[dict]:
        """Apply an action for the current player. Returns event dicts."""
        assert not self.done, "game is over"
        assert self.legal_actions()[action], f"illegal action {action}"
        p, opp = self.turn, 1 - self.turn
        events: list[dict] = []

        if action == A_SHOOT_OPP or action == A_SHOOT_SELF:
            shell = self._draw_shell()
            dmg = 2 if self.sawed else 1
            self.sawed = False
            target = opp if action == A_SHOOT_OPP else p
            if shell == 1:
                self.hp[target] = max(0, self.hp[target] - dmg)
            events.append(
                {"event": "shot", "by": p, "target": target, "shell": shell, "dmg": dmg}
            )
            keep_turn = action == A_SHOOT_SELF and shell == 0
            if not self.hp[0] <= 0 and not self.hp[1] <= 0 and not keep_turn:
                self._pass_turn()
            self._after_shot(events)
            return events

        item = action - A_USE_ITEM
        self.items[p][item] -= 1
        events.append({"event": "item", "by": p, "item": item})
        if item == MAGNIFIER:
            # Pre-draw the chambered shell; only the peeker learns it.
            if self.known_shell < 0:
                self.known_shell = (
                    1 if self.rng.random() < self.live / (self.live + self.blank) else 0
                )
            self.known_to = p
            events.append({"event": "peek", "by": p, "shell": self.known_shell})
        elif item == CIGARETTES:
            self.hp[p] = min(MAX_HP, self.hp[p] + 1)
        elif item == BEER:
            shell = self._draw_shell()
            events.append({"event": "eject", "by": p, "shell": shell})
            if self.live + self.blank == 0:
                events.append(self._reload())
        elif item == HANDSAW:
            self.sawed = True
        elif item == HANDCUFFS:
            self.cuffed[opp] = True
        return events

    # ------------------------------------------------------------------
    def observe(self, player: int | None = None) -> np.ndarray:
        """Observation vector from `player`'s perspective (default: turn)."""
        p = self.turn if player is None else player
        opp = 1 - p
        total = max(1, self.live + self.blank)
        knows = self.known_shell >= 0 and self.known_to in (p, 2)
        obs = np.empty(OBS_DIM, dtype=np.float32)
        obs[0] = self.hp[p] / MAX_HP
        obs[1] = self.hp[opp] / MAX_HP
        obs[2] = self.live / MAX_SHELLS
        obs[3] = self.blank / MAX_SHELLS
        obs[4] = self.live / total  # P(next shell is live) under public info
        obs[5] = 1.0 if knows and self.known_shell == 1 else 0.0
        obs[6] = 1.0 if knows and self.known_shell == 0 else 0.0
        obs[7] = 1.0 if self.sawed else 0.0
        obs[8] = 1.0 if self.cuffed[opp] else 0.0
        obs[9] = 1.0 if self.cuffed[p] else 0.0
        obs[10] = self.round_no / MAX_ROUNDS
        for i in range(N_ITEMS):
            obs[11 + i] = self.items[p][i] / MAX_ITEM_COUNT
            obs[16 + i] = self.items[opp][i] / MAX_ITEM_COUNT

        return obs

    def public_view(self, player: int) -> dict:
        """JSON-friendly state as seen by `player` (for the web app)."""
        opp = 1 - player
        knows = self.known_shell >= 0 and self.known_to in (player, 2)
        return {
            "you": {"hp": self.hp[player], "items": list(self.items[player])},
            "opponent": {"hp": self.hp[opp], "items": list(self.items[opp])},
            "live": self.live,
            "blank": self.blank,
            "your_turn": self.turn == player and not self.done,
            "known_shell": self.known_shell if knows else -1,
            "sawed": self.sawed,
            "you_cuffed_opponent": self.cuffed[opp],
            "opponent_cuffed_you": self.cuffed[player],
            "round": self.round_no,
            "done": self.done,
            "winner": (
                None
                if self.winner < 0
                else ("you" if self.winner == player else "opponent")
            ),
            "legal_actions": self.legal_actions().tolist(),
        }


def new_game(seed: int | None = None) -> GameState:
    return GameState(rng=random.Random(seed))
