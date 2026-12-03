"""Generate, verify, and filter synthetic Water-Jug trajectories using an LLM."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.water_jug import TaskSpec, WaterJugEnv, make_task

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

SYSTEM_PROMPT = (
    "You solve 3-jug water pouring puzzles.\n"
    "Jug indices are 0, 1, 2, all starting at 0 liters.\n"
    "Allowed actions:\n"
    "- fill <i>: fill jug i to its capacity\n"
    "- empty <i>: empty jug i to 0\n"
    "- pour <i> <j>: pour from jug i into jug j until i is empty or j is full (i != j)\n\n"
    'Track intermediate jug levels step by step in "plan", then output the final action list.\n'
    'Reply ONLY with a valid JSON object: {"plan": "...", "actions": ["fill 0", "pour 0 2", ...]} '
    "with at most max_steps actions so that at least one jug ends with exactly target liters."
)


def _load_env() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def _task_prompt(task: TaskSpec) -> str:
    return (
        f"Jug capacities (in liters): jug 0 = {task.capacities[0]}L, "
        f"jug 1 = {task.capacities[1]}L, jug 2 = {task.capacities[2]}L.\n"
        f"Initial levels: [0, 0, 0].\n"
        f"Goal: reach exactly {task.target}L in any jug within at most {task.max_steps} steps.\n"
        f"Return JSON with key \"actions\"."
    )


def _parse_actions(raw_text: str) -> tuple[list[str] | None, str | None]:
    cleaned = re.sub(r"```(?:json)?", "", raw_text or "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return None, "No JSON object in model output"
    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}"
    if not isinstance(obj, dict) or not isinstance(obj.get("actions"), list):
        return None, "Missing 'actions' list in JSON"
    return [str(a) for a in obj["actions"]], None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tasks", type=int, default=10)
    ap.add_argument("--k-rollouts", type=int, default=3)
    ap.add_argument("--start-seed", type=int, default=100)
    ap.add_argument("--min-interval", type=float, default=4.2)
    args = ap.parse_args()

    _load_env()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    model = os.getenv("LLM_MODEL", "gemini-flash-lite-latest")
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY or OPENAI_API_KEY in .env")

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=30)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    accepted: list[dict] = []
    rejected: list[dict] = []
    by_task: dict[int, dict[str, list[dict]]] = defaultdict(lambda: {"pass": [], "fail": []})

    total = args.n_tasks * args.k_rollouts
    done = 0
    for seed in range(args.start_seed, args.start_seed + args.n_tasks):
        task = make_task(seed)
        prompt = _task_prompt(task)
        for rollout in range(args.k_rollouts):
            done += 1
            t0 = time.time()
            raw_reply = ""
            for attempt in range(4):
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        temperature=0.7,
                        max_completion_tokens=600,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                    )
                    raw_reply = resp.choices[0].message.content or ""
                    break
                except Exception as exc:
                    if attempt == 3:
                        raw_reply = f"API_ERROR: {exc}"
                    else:
                        wait = 2**attempt * 4
                        print(f"  [retry {attempt+1}] {exc} -> sleep {wait}s")
                        time.sleep(wait)

            actions, parse_err = _parse_actions(raw_reply)
            if parse_err is not None or actions is None:
                row = {
                    "seed": seed,
                    "rollout": rollout,
                    "model": model,
                    "capacities": list(task.capacities),
                    "target": task.target,
                    "optimal_steps": task.optimal_steps,
                    "max_steps": task.max_steps,
                    "prompt": prompt,
                    "raw_reply": raw_reply,
                    "actions": [],
                    "trajectory": [],
                    "passed": False,
                    "reason": parse_err or "Parse error",
                }
                rejected.append(row)
                by_task[seed]["fail"].append(row)
                print(f"[{done}/{total}] seed={seed} r={rollout} FAIL: {row['reason']}")
            else:
                ver, hist, _ = WaterJugEnv.replay_and_verify(seed, actions)
                row = {
                    "seed": seed,
                    "rollout": rollout,
                    "model": model,
                    "capacities": list(task.capacities),
                    "target": task.target,
                    "optimal_steps": task.optimal_steps,
                    "max_steps": task.max_steps,
                    "prompt": prompt,
                    "raw_reply": raw_reply,
                    "actions": actions,
                    "trajectory": hist,
                    "steps_used": ver.steps_used,
                    "final_levels": list(ver.final_levels),
                    "passed": ver.passed,
                    "reason": ver.reason,
                }
                if ver.passed:
                    accepted.append(row)
                    by_task[seed]["pass"].append(row)
                else:
                    rejected.append(row)
                    by_task[seed]["fail"].append(row)
                tag = "PASS" if ver.passed else "FAIL"
                print(f"[{done}/{total}] seed={seed} r={rollout} {tag}: {ver.reason}")

            elapsed = time.time() - t0
            if done < total and elapsed < args.min_interval:
                time.sleep(args.min_interval - elapsed)

    # Build DPO pairs for tasks that have BOTH pass and fail
    dpo_pairs = []
    all_pass_tasks = 0
    all_fail_tasks = 0
    mixed_tasks = 0
    for seed in sorted(by_task):
        passes = by_task[seed]["pass"]
        fails = by_task[seed]["fail"]
        if passes and fails:
            mixed_tasks += 1
            dpo_pairs.append({
                "seed": seed,
                "prompt": passes[0]["prompt"],
                "chosen": passes[0]["raw_reply"],
                "rejected": fails[0]["raw_reply"],
                "chosen_steps": passes[0]["steps_used"],
                "rejected_reason": fails[0]["reason"],
            })
        elif passes:
            all_pass_tasks += 1
        else:
            all_fail_tasks += 1

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")

    write_jsonl(DATA_DIR / "accepted.jsonl", accepted)
    write_jsonl(DATA_DIR / "rejected.jsonl", rejected)
    write_jsonl(DATA_DIR / "dpo_pairs.jsonl", dpo_pairs)

    fail_reasons = Counter(r["reason"].split(":")[0].split("(")[0].strip() for r in rejected)
    stats = {
        "model": model,
        "n_tasks": args.n_tasks,
        "k_rollouts": args.k_rollouts,
        "total_runs": total,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "pass_rate": round(len(accepted) / max(1, total), 4),
        "tasks_with_at_least_one_pass_sft": all_pass_tasks + mixed_tasks,
        "tasks_with_both_pass_and_fail_dpo": mixed_tasks,
        "tasks_all_pass": all_pass_tasks,
        "tasks_all_fail": all_fail_tasks,
        "dpo_pairs_count": len(dpo_pairs),
        "rejection_breakdown": dict(fail_reasons.most_common()),
    }
    (DATA_DIR / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== DATASET STATS ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
