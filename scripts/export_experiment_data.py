"""Write a v1 protocol's training, validation and test documents as JSONL for the native trainer.

The documents are chosen by v1's own code, from the pinned corpus snapshot and the protocol file, so a native
run trains on and is scored over exactly what v1 would use: the whole-work split, the seeded shuffle of the
training side, and the seeded, capped samples of the held-out sides (selected with the protocol's selection
vocabulary). Packing and the token cap on training happen in the native trainer with the same rule as v1's
``pack_units``.

    python scripts/export_experiment_data.py --protocol configs/experiments/E2637.toml \\
        --corpus-snapshot data/corpora/.../snapshot.json --out data/experiments/E2637/data

Writes ``train.jsonl``, ``validation.jsonl``, ``test.jsonl``, one ``test-<register>.jsonl`` per partition and
``manifest.json`` (counts, digests, and v1's own description of the run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from chakaso.training.packing import select_units_by_token_cap
from chakaso.training.protocol import load_plan
from chakaso.training.subword import SubwordVocabulary
from chakaso.training.subword_experiment import (
    _sampled_units,
    _training_units,
    pin_and_split,
)

ROOT = Path(__file__).resolve().parent.parent


def _write(path: Path, units: tuple[Any, ...]) -> dict[str, Any]:
    lines = [
        json.dumps(
            {"id": unit.identifier, "group": unit.group, "text": unit.text}, ensure_ascii=False
        )
        for unit in units
    ]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(data)
    return {
        "documents": len(units),
        "characters": sum(len(unit.text) for unit in units),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--corpus-snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    plan = load_plan(
        arguments.protocol,
        root=ROOT,
        work_dir=arguments.out / "work",
        fixed={"corpus_snapshot": arguments.corpus_snapshot},
    )
    manifest, _origin, _snapshot, split = pin_and_split(plan)
    training = _training_units(
        split.train,
        plan.training_group_prefixes,
        shuffle_seed=plan.effective_split_seed if plan.shuffle_training_units else None,
    )
    selection = (
        None
        if plan.evaluation_selection_tokenizer_file is None
        else SubwordVocabulary.load(plan.evaluation_selection_tokenizer_file)
    )

    def held_out(units: tuple[Any, ...], cap: int | None) -> tuple[Any, ...]:
        sampled = _sampled_units(units, cap, plan.effective_split_seed)
        if selection is None or cap is None:
            message = "this exporter needs a protocol with a selection vocabulary and capped held-out sides"
            raise SystemExit(message)
        return select_units_by_token_cap(sampled, selection, cap)

    report: dict[str, Any] = {
        "protocol": str(arguments.protocol),
        "corpus_fingerprint": manifest.fingerprint,
        "split_seed": plan.effective_split_seed,
        "max_training_tokens": plan.max_training_tokens,
        "files": {},
    }
    files = report["files"]
    files["train"] = _write(arguments.out / "train.jsonl", training)
    files["validation"] = _write(
        arguments.out / "validation.jsonl", held_out(split.validation, plan.max_validation_tokens)
    )
    files["test"] = _write(arguments.out / "test.jsonl", held_out(split.test, plan.max_test_tokens))
    for prefix in plan.test_partitions or ():
        units = tuple(unit for unit in split.test if unit.group.startswith(prefix))
        files[f"test-{prefix}"] = _write(
            arguments.out / f"test-{prefix.rstrip('-')}.jsonl",
            held_out(units, plan.max_test_tokens),
        )
    (arguments.out / "manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
