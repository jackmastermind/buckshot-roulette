import random

import numpy as np
import pytest

from buckshot.game import (
    A_SHOOT_OPP,
    A_SHOOT_SELF,
    A_USE_ITEM,
    BEER,
    CIGARETTES,
    HANDCUFFS,
    HANDSAW,
    MAGNIFIER,
    MAX_HP,
    N_ACTIONS,
    OBS_DIM,
    new_game,
)


def test_random_playthroughs_terminate_and_stay_consistent():
    rng = random.Random(0)
    for seed in range(300):
        g = new_game(seed)
        steps = 0
        while not g.done:
            mask = g.legal_actions()
            assert mask.any()
            a = rng.choice(np.flatnonzero(mask).tolist())
            g.step(int(a))
            steps += 1
            assert 0 <= g.hp[0] <= MAX_HP and 0 <= g.hp[1] <= MAX_HP
            assert g.live >= 0 and g.blank >= 0
            if not g.done:
                assert g.live + g.blank >= 1
            assert steps < 2000
        assert g.winner in (-1, 0, 1)
        if g.winner >= 0:
            assert g.hp[1 - g.winner] == 0


def test_observation_shape_and_bounds():
    g = new_game(1)
    rng = random.Random(1)
    for _ in range(50):
        if g.done:
            break
        for p in (0, 1):
            obs = g.observe(p)
            assert obs.shape == (OBS_DIM,)
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
        g.step(int(rng.choice(np.flatnonzero(g.legal_actions()).tolist())))


def test_blank_self_shot_keeps_turn_live_passes():
    g = new_game(0)
    g.live, g.blank = 0, 2  # force blanks
    g.known_shell = -1
    p = g.turn
    g.step(A_SHOOT_SELF)
    assert g.turn == p
    g = new_game(0)
    g.live, g.blank = 2, 0  # force live
    g.known_shell = -1
    p = g.turn
    hp_before = g.hp[p]
    g.step(A_SHOOT_SELF)
    assert g.hp[p] == hp_before - 1
    assert g.turn == 1 - p


def test_handsaw_doubles_damage_once():
    g = new_game(0)
    g.live, g.blank = 3, 0
    g.items[g.turn][HANDSAW] = 1
    p, opp = g.turn, 1 - g.turn
    g.step(A_USE_ITEM + HANDSAW)
    assert g.sawed and g.turn == p
    g.step(A_SHOOT_OPP)
    assert g.hp[opp] == MAX_HP - 2
    assert not g.sawed


def test_handcuffs_skip_opponent_turn():
    g = new_game(0)
    g.live, g.blank = 8, 0
    g.hp = [4, 4]
    g.items[g.turn][HANDCUFFS] = 1
    p = g.turn
    g.step(A_USE_ITEM + HANDCUFFS)
    g.step(A_SHOOT_OPP)  # live shot would normally pass the turn
    assert g.turn == p  # opponent was cuffed -> we keep the turn
    g.step(A_SHOOT_OPP)
    assert g.turn == 1 - p  # cuffs consumed, turn passes normally


def test_magnifier_is_private():
    g = new_game(0)
    g.items[g.turn][MAGNIFIER] = 1
    p = g.turn
    g.step(A_USE_ITEM + MAGNIFIER)
    assert g.known_shell in (0, 1) and g.known_to == p
    obs_peeker = g.observe(p)
    obs_other = g.observe(1 - p)
    assert obs_peeker[5] + obs_peeker[6] == 1.0  # peeker sees the shell
    assert obs_other[5] == 0.0 and obs_other[6] == 0.0  # opponent does not


def test_beer_consumes_known_shell():
    g = new_game(0)
    g.live, g.blank = 1, 1
    g.items[g.turn][BEER] = 1
    g.items[g.turn][MAGNIFIER] = 1
    g.step(A_USE_ITEM + MAGNIFIER)
    known = g.known_shell
    g.step(A_USE_ITEM + BEER)
    if known == 1:
        assert g.live == 0
    else:
        assert g.blank == 0
    assert g.known_shell == -1


def test_cigarettes_masked_at_full_hp():
    g = new_game(0)
    g.items[g.turn][CIGARETTES] = 1
    assert not g.legal_actions()[A_USE_ITEM + CIGARETTES]
    g.hp[g.turn] = 2
    assert g.legal_actions()[A_USE_ITEM + CIGARETTES]
    g.step(A_USE_ITEM + CIGARETTES)
    assert g.hp[g.turn] == 3


def test_illegal_action_raises():
    g = new_game(0)
    g.items[g.turn][HANDSAW] = 0
    with pytest.raises(AssertionError):
        g.step(A_USE_ITEM + HANDSAW)


def test_gym_env_api():
    from buckshot.env import BuckshotEnv

    env = BuckshotEnv(seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    done, steps = False, 0
    rng = np.random.default_rng(0)
    while not done and steps < 1000:
        a = int(rng.choice(np.flatnonzero(info["action_mask"])))
        obs, reward, done, trunc, info = env.step(a)
        steps += 1
    assert done and reward in (-1.0, 0.0, 1.0)
