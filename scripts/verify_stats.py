"""Independently re-verify every row in data/accepted.jsonl and data/rejected.jsonl."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.water_jug import WaterJugEnv

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    acc = load_jsonl(DATA_DIR / "accepted.jsonl")
    rej = load_jsonl(DATA_DIR / "rejected.jsonl")
    stats = json.loads((DATA_DIR / "stats.json").read_text(encoding="utf-8"))

    for row in acc:
        ver, _, _ = WaterJugEnv.replay_and_verify(row["seed"], row["actions"])
        assert ver.passed, f"Accepted row failed re-verification: seed={row['seed']} -> {ver.reason}"

    for row in rej:
        if row["actions"]:
            ver, _, _ = WaterJugEnv.replay_and_verify(row["seed"], row["actions"])
            assert not ver.passed, f"Rejected row passed re-verification: seed={row['seed']}"

    assert len(acc) == stats["accepted_count"], (len(acc), stats["accepted_count"])
    assert len(rej) == stats["rejected_count"], (len(rej), stats["rejected_count"])
    assert len(acc) + len(rej) == stats["total_runs"]
    print(f"VERIFIED OK: {len(acc)} accepted + {len(rej)} rejected = {stats['total_runs']} total (pass_rate={stats['pass_rate']})")


if __name__ == "__main__":
    main()
