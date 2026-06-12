"""Web app for playing Buckshot Roulette against trained models.

    python -m uvicorn webapp.server:app --host 0.0.0.0 --port 8000

The human always sits in seat 0; the model ("the Dealer") sits in seat 1.
Who fires first is randomized per game. The server keeps games in memory
and never sends hidden information (the Dealer's magnifier peeks) to the
client.
"""

from __future__ import annotations

import os
import random
import sys
import uuid
from collections import OrderedDict

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from buckshot.agents import MCTSAgent, PolicyAgent, RandomAgent  # noqa: E402
from buckshot.game import ACTION_NAMES, ITEM_NAMES, GameState  # noqa: E402

CKPT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
HUMAN, DEALER = 0, 1
MAX_SESSIONS = 500

app = FastAPI(title="Buckshot Roulette")
sessions: OrderedDict[str, dict] = OrderedDict()
_agents: dict[str, object] = {}


def get_agent(kind: str):
    if kind in _agents:
        return _agents[kind]
    if kind == "random":
        agent = RandomAgent()
    elif kind == "ppo":
        agent = PolicyAgent.from_checkpoint(os.path.join(CKPT_DIR, "ppo.pt"), name="ppo")
    elif kind == "alphazero":
        agent = MCTSAgent.from_checkpoint(
            os.path.join(CKPT_DIR, "az.pt"), sims=150, name="alphazero"
        )
    else:
        raise HTTPException(400, f"unknown opponent '{kind}'")
    _agents[kind] = agent
    return agent


def format_events(events: list[dict]) -> list[str]:
    """Human-readable log lines from the human player's perspective."""
    lines = []
    for ev in events:
        kind = ev["event"]
        if kind == "shot":
            who = "You" if ev["by"] == HUMAN else "The Dealer"
            target = "yourself" if ev["target"] == ev["by"] else (
                "the Dealer" if ev["target"] == DEALER else "you"
            )
            if ev["shell"] == 1:
                lines.append(f"{who} fired at {target} — LIVE ROUND! ({ev['dmg']} damage)")
            else:
                lines.append(f"{who} fired at {target} — click. Blank.")
        elif kind == "item":
            who = "You" if ev["by"] == HUMAN else "The Dealer"
            lines.append(f"{who} used {ITEM_NAMES[ev['item']]}.")
        elif kind == "peek":
            if ev["by"] == HUMAN:
                shell = "LIVE" if ev["shell"] == 1 else "blank"
                lines.append(f"You peek into the chamber... the next shell is {shell}.")
            else:
                lines.append("The Dealer peers into the chamber...")
        elif kind == "eject":
            shell = "LIVE" if ev["shell"] == 1 else "blank"
            lines.append(f"A {shell} shell clatters to the floor.")
        elif kind == "reload":
            lines.append(
                f"The shotgun is reloaded: {ev['live']} live, {ev['blank']} blank. "
                "Items are dealt."
            )
        elif kind == "game_over":
            lines.append("You win!" if ev["winner"] == HUMAN else "The Dealer wins.")
        elif kind == "draw":
            lines.append("The Dealer is bored. Nobody wins.")
    return lines


def run_dealer(sess: dict) -> list[str]:
    g: GameState = sess["game"]
    lines = []
    while not g.done and g.turn == DEALER:
        action = sess["agent"].act(g)
        lines.append(f"[Dealer chooses: {ACTION_NAMES[action]}]")
        lines += format_events(g.step(action))
    return lines


class NewGame(BaseModel):
    opponent: str = "alphazero"


class Action(BaseModel):
    action: int


@app.post("/api/new")
def new_game_route(req: NewGame):
    agent = get_agent(req.opponent)
    g = GameState(rng=random.Random())
    g.turn = random.randrange(2)
    sess = {"game": g, "agent": agent, "opponent": req.opponent}
    game_id = uuid.uuid4().hex[:12]
    sessions[game_id] = sess
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    log = [
        f"New game vs {req.opponent}. The shotgun holds "
        f"{g.live} live and {g.blank} blank shells.",
        "You go first." if g.turn == HUMAN else "The Dealer goes first.",
    ]
    log += run_dealer(sess)
    return {"game_id": game_id, "log": log, "state": g.public_view(HUMAN)}


@app.post("/api/game/{game_id}/action")
def action_route(game_id: str, req: Action):
    sess = sessions.get(game_id)
    if sess is None:
        raise HTTPException(404, "game not found (it may have expired)")
    g: GameState = sess["game"]
    if g.done:
        raise HTTPException(400, "game is over")
    if g.turn != HUMAN:
        raise HTTPException(400, "not your turn")
    if not g.legal_actions()[req.action]:
        raise HTTPException(400, "illegal action")
    log = format_events(g.step(req.action))
    log += run_dealer(sess)
    return {"log": log, "state": g.public_view(HUMAN)}


static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(static_dir, "index.html"))
