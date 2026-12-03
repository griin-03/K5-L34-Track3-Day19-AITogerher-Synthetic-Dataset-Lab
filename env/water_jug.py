from __future__ import annotations

import random
import re
from collections import deque
from dataclasses import dataclass, field

_FILL_EMPTY_RE = re.compile(r"^(fill|empty)\s+([0-2])$")
_POUR_RE = re.compile(r"^pour\s+([0-2])\s+([0-2])$")


@dataclass(frozen=True)
class TaskSpec:
    seed: int
    capacities: tuple[int, int, int]
    target: int
    optimal_steps: int
    max_steps: int


@dataclass
class VerifyResult:
    passed: bool
    reason: str
    steps_used: int = 0
    final_levels: tuple[int, int, int] = (0, 0, 0)


def bfs_solve(capacities: tuple[int, int, int], target: int, max_depth: int = 12) -> list[str] | None:
    """Reference shortest-path solver to guarantee every generated task is solvable."""

    start = (0, 0, 0)
    if target in start:
        return []
    visited = {start}
    queue: deque[tuple[tuple[int, int, int], list[str]]] = deque([(start, [])])
    while queue:
        levels, path = queue.popleft()
        if len(path) >= max_depth:
            continue
        candidates: list[tuple[str, tuple[int, int, int]]] = []
        for i in range(3):
            if levels[i] < capacities[i]:
                nxt = list(levels)
                nxt[i] = capacities[i]
                candidates.append((f"fill {i}", tuple(nxt)))  # type: ignore[arg-type]
            if levels[i] > 0:
                nxt = list(levels)
                nxt[i] = 0
                candidates.append((f"empty {i}", tuple(nxt)))  # type: ignore[arg-type]
            for j in range(3):
                if i != j and levels[i] > 0 and levels[j] < capacities[j]:
                    amt = min(levels[i], capacities[j] - levels[j])
                    nxt = list(levels)
                    nxt[i] -= amt
                    nxt[j] += amt
                    candidates.append((f"pour {i} {j}", tuple(nxt)))  # type: ignore[arg-type]
        for act, nxt_levels in candidates:
            if target in nxt_levels:
                return path + [act]
            if nxt_levels not in visited:
                visited.add(nxt_levels)
                queue.append((nxt_levels, path + [act]))
    return None


def make_task(seed: int) -> TaskSpec:
    """Deterministically generate a solvable 3-jug task of medium difficulty (2..4 optimal steps)."""

    rng = random.Random(seed)
    for _ in range(200):
        caps = tuple(sorted(rng.sample(range(3, 16), 3)))
        target = rng.randint(1, caps[2] - 1)
        if target in caps:
            continue
        sol = bfs_solve(caps, target, max_depth=5)  # type: ignore[arg-type]
        if sol is not None and 2 <= len(sol) <= 4:
            return TaskSpec(
                seed=seed,
                capacities=caps,  # type: ignore[arg-type]
                target=target,
                optimal_steps=len(sol),
                max_steps=len(sol) + 2,
            )
    # Fallback guaranteed solvable task
    return TaskSpec(seed=seed, capacities=(3, 5, 8), target=4, optimal_steps=6, max_steps=8)


@dataclass
class WaterJugEnv:
    """Deterministic 3-jug state-transition environment with replay-based verifier."""

    task: TaskSpec | None = None
    levels: tuple[int, int, int] = (0, 0, 0)
    history: list[dict] = field(default_factory=list)
    invalid_action: str | None = None

    def reset(self, seed: int) -> TaskSpec:
        self.task = make_task(seed)
        self.levels = (0, 0, 0)
        self.history = []
        self.invalid_action = None
        return self.task

    def actions_description(self) -> str:
        return (
            "Allowed actions (one per step):\n"
            "- fill <i>       (fill jug i in {0,1,2} to its capacity)\n"
            "- empty <i>      (empty jug i in {0,1,2} to 0)\n"
            "- pour <i> <j>   (pour from jug i into jug j, i != j)"
        )

    def step(self, action: str) -> tuple[tuple[int, int, int], str]:
        if self.task is None:
            raise RuntimeError("Call reset(seed) before step().")
        act = (action or "").strip().lower()
        caps = self.task.capacities
        cur = list(self.levels)

        m_fe = _FILL_EMPTY_RE.match(act)
        m_p = _POUR_RE.match(act)
        if m_fe:
            op, idx = m_fe.group(1), int(m_fe.group(2))
            if op == "fill":
                cur[idx] = caps[idx]
            else:
                cur[idx] = 0
        elif m_p:
            i, j = int(m_p.group(1)), int(m_p.group(2))
            if i == j:
                self.invalid_action = f"Self-pour is not allowed: {action!r}"
                self.history.append({"action": act, "levels": list(self.levels), "error": self.invalid_action})
                return self.levels, f"ERROR: {self.invalid_action}"
            amt = min(cur[i], caps[j] - cur[j])
            cur[i] -= amt
            cur[j] += amt
        else:
            self.invalid_action = f"Malformed or out-of-bounds action: {action!r}"
            self.history.append({"action": act, "levels": list(self.levels), "error": self.invalid_action})
            return self.levels, f"ERROR: {self.invalid_action}"

        self.levels = tuple(cur)  # type: ignore[assignment]
        self.history.append({"action": act, "levels": list(self.levels)})
        return self.levels, f"levels={list(self.levels)}"

    def verify(self) -> VerifyResult:
        if self.task is None:
            return VerifyResult(False, "Environment not reset")
        if self.invalid_action:
            return VerifyResult(False, self.invalid_action, len(self.history), self.levels)
        if len(self.history) == 0:
            return VerifyResult(False, "Empty action trajectory", 0, self.levels)
        if len(self.history) > self.task.max_steps:
            return VerifyResult(
                False,
                f"Exceeded max_steps ({len(self.history)} > {self.task.max_steps})",
                len(self.history),
                self.levels,
            )
        if self.task.target not in self.levels:
            return VerifyResult(
                False,
                f"Target {self.task.target}L not reached; final levels={list(self.levels)}",
                len(self.history),
                self.levels,
            )
        return VerifyResult(
            True,
            f"PASS: reached {self.task.target}L in {len(self.history)}/{self.task.max_steps} steps",
            len(self.history),
            self.levels,
        )

    @staticmethod
    def replay_and_verify(seed: int, actions: list[str]) -> tuple[VerifyResult, list[dict], TaskSpec]:
        """Replay raw action list from clean reset(seed) so no intermediate state can be spoofed."""

        env = WaterJugEnv()
        task = env.reset(seed)
        for act in actions:
            env.step(act)
            if env.invalid_action:
                break
        return env.verify(), env.history, task
