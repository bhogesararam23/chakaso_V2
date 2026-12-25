"""R1's exit check: v1's scorer and ``chakaso-rs evaluate`` on one checkpoint and one set of documents.

    python scripts/evaluator_parity.py --model data/.../best --data data/.../test.jsonl

The checkpoint is loaded into v1's ``ChakasoDecoder``, the documents are packed by v1's ``pack_units`` and
scored by v1's ``score_model_on_examples`` and ``metrics_from_scores``. It exits non-zero if the two bits per
character differ by more than 1e-4, or if the positions or characters counted differ at all. Only a model v1
can express (no grouped-query attention) can be checked.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch

from chakaso.native import read_safetensors
from chakaso.training.data import TextUnit
from chakaso.training.decoder import ChakasoDecoder, DecoderConfig
from chakaso.training.model_metrics import metrics_from_scores
from chakaso.training.nn_evaluation import score_model_on_examples
from chakaso.training.packing import pack_units
from chakaso.training.subword import SubwordVocabulary

TOLERANCE = 1e-4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/chakaso-rs"))
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()

    stored = read_safetensors(arguments.model / "model.safetensors")
    config = json.loads(stored.metadata["config"])
    heads = config.pop("num_kv_heads", None)
    if heads not in (None, config["num_heads"]):
        message = "v1 has no grouped-query attention; check a model with kv heads equal to heads"
        raise SystemExit(message)
    model = ChakasoDecoder(DecoderConfig(**config))
    state = {
        name: torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(shape)
        for name, (shape, data) in stored.tensors.items()
    }
    if model.config.tie_embeddings:
        state["head.weight"] = state["token_embedding.weight"]
    model.load_state_dict(state)

    vocabulary = SubwordVocabulary.load(arguments.model / "vocabulary.json")
    rows = [json.loads(line) for line in arguments.data.read_text("utf-8").splitlines() if line]
    units = tuple(
        TextUnit(identifier=row["id"], text=row["text"], group=row.get("group", "")) for row in rows
    )
    batch = pack_units(units, vocabulary, context_length=model.config.context_length)
    nats, targets, predictions = score_model_on_examples(model, batch.examples, batch_size=32)
    reference = metrics_from_scores(nats, targets, predictions, vocabulary)

    output = subprocess.run(
        [
            str(arguments.binary),
            "evaluate",
            "--model",
            str(arguments.model),
            "--data",
            str(arguments.data),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    native = json.loads(output)
    difference = abs(native["bits_per_character"] - reference.bits_per_character)
    report = {
        "v1_bits_per_character": reference.bits_per_character,
        "native_bits_per_character": native["bits_per_character"],
        "absolute_difference": difference,
        "v1_positions": reference.positions_scored,
        "native_positions": native["positions"],
        "v1_characters": reference.characters_scored,
        "native_characters": native["characters"],
        "documents": len(units),
    }
    print(json.dumps(report, indent=2))
    if arguments.report:
        arguments.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    agrees = (
        difference <= TOLERANCE
        and reference.positions_scored == native["positions"]
        and reference.characters_scored == native["characters"]
    )
    return 0 if agrees else 1


if __name__ == "__main__":
    raise SystemExit(main())
