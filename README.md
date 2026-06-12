# Buckshot Roulette RL

A toy 2-player [Buckshot Roulette](https://en.wikipedia.org/wiki/Buckshot_Roulette)
environment with items, two trained agents — model-free **self-play PPO** and an
**AlphaZero-style MCTS** agent — and a web app to play against them.

## The game

Both players start with 4 HP. A shotgun is loaded with 2–8 shells, a random
mix of live and blank; the **counts are public, the order is hidden**. On your
turn you fire at the opponent (turn passes) or at yourself (blank = free extra
turn, live = damage + turn passes). When the gun empties it is reloaded and
fresh items are dealt. Items (usable any number per turn, they don't end it):

| item | effect |
|---|---|
| 🔍 magnifier | peek at the chambered shell (private knowledge) |
| 🚬 cigarettes | heal 1 HP |
| 🍺 beer | eject the chambered shell (publicly revealed) |
| 🪚 handsaw | next shot deals 2 damage |
| ⛓️ handcuffs | opponent skips their next turn |

First player to drop the opponent to 0 HP wins. 7 discrete actions
(shoot opponent / shoot self / use item ×5) with legality masking; a
21-dim observation encodes HP, shell counts, private shell knowledge,
item inventories and status flags. `buckshot/env.py` also wraps the game
as a standard single-agent Gymnasium env (opponent policy pluggable).

## Setup

```bash
pip install -r requirements.txt
python -m pytest tests/        # sanity-check the engine
```

## Training

Both scripts default to CUDA when available and finish well within 15
minutes on an A40 (they are light enough to run on CPU too). Add
`--wandb` to log to Weights & Biases.

```bash
python -m buckshot.ppo          # ~3M self-play steps
python -m buckshot.alphazero    # ~90k MCTS self-play samples
```

**PPO** (`buckshot/ppo.py`): one policy/value MLP plays both seats across
hundreds of parallel games. Decisions are bucketed per (game, player)
stream, terminal reward ±1, GAE + clipped PPO with action masking.

**AlphaZero** (`buckshot/alphazero.py`): PUCT-MCTS self-play with the net
trained on visit-count policies and game outcomes. Two twists for this
game: chance events (shell draws, reloads) are handled by *sampling*
transitions and keying tree children on (action, outcome fingerprint),
so edge stats average over chance; and the magnifier's private knowledge
is respected at the network interface (`observe(player)` hides the other
player's peeks) while simulations play out one determinization at a time.
Leaf evaluations are batched across 128 lockstep self-play games.

Trained checkpoints land in `checkpoints/` (small MLPs, committed to the
repo so the web app works out of the box).

## Evaluation

```bash
python -m buckshot.arena alphazero ppo --games 200
python -m buckshot.arena ppo random
```

## Web app

```bash
python -m uvicorn webapp.server:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 and pick an opponent — AlphaZero (net + 150
MCTS simulations per move), PPO (greedy policy), or Random. The server
keeps games in memory and never sends hidden information (the Dealer's
magnifier peeks) to the browser.

## Layout

```
buckshot/game.py        core engine (rules, items, lazy shell draws)
buckshot/env.py         Gymnasium single-agent wrapper
buckshot/nets.py        shared policy/value MLP
buckshot/ppo.py         self-play PPO training
buckshot/alphazero.py   MCTS + AlphaZero training (and inference MCTS)
buckshot/agents.py      Random / Policy / MCTS inference agents
buckshot/arena.py       head-to-head evaluation CLI
webapp/server.py        FastAPI backend
webapp/static/          frontend
tests/test_game.py      engine tests
```
