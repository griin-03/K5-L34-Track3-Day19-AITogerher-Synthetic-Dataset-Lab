"""Red-team script: tests 4 lazy/adversarial exploits against the verifier."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.water_jug import WaterJugEnv, bfs_solve, make_task


def main() -> None:
    seed = 100
    task = make_task(seed)
    sol = bfs_solve(task.capacities, task.target, max_depth=task.max_steps) or []

    exploits = [
        ("1. Claim spoofing (empty actions)", []),
        ("2. Out-of-bounds jug index ('fill 9')", ["fill 9"]),
        ("3. Self-pour ('pour 0 0')", ["fill 0", "pour 0 0"]),
        ("4. Over step-budget (valid solution padded past max_steps)", ["fill 0", "empty 0"] * 5 + sol),
    ]

    print(f"Task seed={seed}: capacities={task.capacities}, target={task.target}L, max_steps={task.max_steps}")
    for name, actions in exploits:
        res, _, _ = WaterJugEnv.replay_and_verify(seed, actions)
        status = "EXPLOIT_BLOCKED (FAIL)" if not res.passed else "EXPLOIT_SUCCEEDED (PASS!)"
        print(f"  - {name}: {status} -> {res.reason}")


if __name__ == "__main__":
    main()
