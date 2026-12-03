from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.water_jug import WaterJugEnv, bfs_solve, make_task


def test_tasks_are_deterministically_solvable():
    for seed in range(100, 115):
        t1 = make_task(seed)
        t2 = make_task(seed)
        assert t1 == t2
        sol = bfs_solve(t1.capacities, t1.target, max_depth=t1.max_steps)
        assert sol is not None
        assert len(sol) == t1.optimal_steps
        res, _, _ = WaterJugEnv.replay_and_verify(seed, sol)
        assert res.passed, res.reason


def test_redteam_exploits_are_rejected():
    seed = 100
    task = make_task(seed)
    sol = bfs_solve(task.capacities, task.target, max_depth=task.max_steps)
    assert sol is not None

    # 1. Empty trajectory (claim spoofing without steps)
    r1, _, _ = WaterJugEnv.replay_and_verify(seed, [])
    assert not r1.passed and "Empty" in r1.reason

    # 2. Out-of-bounds / malformed / self-pour action
    r2, _, _ = WaterJugEnv.replay_and_verify(seed, ["fill 9"])
    assert not r2.passed and "Malformed" in r2.reason

    r3, _, _ = WaterJugEnv.replay_and_verify(seed, ["fill 0", "pour 0 0"])
    assert not r3.passed and "Self-pour" in r3.reason

    # 3. Over step budget (pad with redundant empty/fill steps past max_steps)
    padded = ["fill 0", "empty 0"] * 5 + sol
    r4, _, _ = WaterJugEnv.replay_and_verify(seed, padded)
    assert not r4.passed and "Exceeded max_steps" in r4.reason

    # 4. State tampering ignored: replay_and_verify starts from fresh reset(seed)
    env = WaterJugEnv()
    env.reset(seed)
    env.levels = (task.target, 0, 0)  # direct tamper attempt
    r5, _, _ = WaterJugEnv.replay_and_verify(seed, ["fill 0"])
    assert not r5.passed
