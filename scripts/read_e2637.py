"""Read E2637's six results and print the verdict experiments/E2637/record.md declared before they existed.

python scripts/read_e2637.py [experiments/E2637/results]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SEEDS = (7, 13, 17)
BAND = 0.005
REGISTERS = ("prose", "science", "technology", "medicine", "mathematics")


def o1(result: dict) -> float:
    """The equal-weight mean of the five register partitions' bits per character."""
    return sum(result["test"][f"test-{r}"]["bits_per_character"] for r in REGISTERS) / len(
        REGISTERS
    )


def verdict(deltas: list[float]) -> str:
    """Δ = O1(2 kv heads) - O1(8 kv heads) per seed; positive means the smaller cache costs loss."""
    mean = sum(deltas) / len(deltas)
    if mean <= BAND and all(d <= BAND for d in deltas):
        return "G-a: no material cost"
    if mean > BAND and all(d > 0 for d in deltas):
        return "G-b: material cost"
    return "G-c: unresolved"


def main() -> int:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/E2637/results")
    rows = {}
    for seed in SEEDS:
        for kv in (8, 2):
            path = directory / f"seed{seed}-kv{kv}.json"
            if not path.is_file():
                print(f"missing {path}; the reading needs all six", file=sys.stderr)
                return 1
            rows[seed, kv] = json.loads(path.read_text(encoding="utf-8"))
    print(f"{'seed':>4} {'kv':>3} {'O1':>9} {'pack':>9} {'best step':>9} {'params':>9}")
    for (seed, kv), r in rows.items():
        best = r["report"]["best_validation"]["step"]
        print(
            f"{seed:>4} {kv:>3} {o1(r):>9.5f} {r['test']['test']['bits_per_character']:>9.5f} {best:>9} "
            f"{r['report']['parameter_count']:>9}"
        )
    deltas = [o1(rows[s, 2]) - o1(rows[s, 8]) for s in SEEDS]
    pack = [
        rows[s, 2]["test"]["test"]["bits_per_character"]
        - rows[s, 8]["test"]["test"]["bits_per_character"]
        for s in SEEDS
    ]
    print(f"delta O1 per seed: {[round(d, 5) for d in deltas]}, mean {sum(deltas) / 3:+.5f}")
    print(f"delta whole pack per seed: {[round(d, 5) for d in pack]}")
    for r in REGISTERS:
        d = [
            rows[s, 2]["test"][f"test-{r}"]["bits_per_character"]
            - rows[s, 8]["test"][f"test-{r}"]["bits_per_character"]
            for s in SEEDS
        ]
        print(f"  {r:<12} mean delta {sum(d) / 3:+.5f}")
    print("verdict:", verdict(deltas))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
