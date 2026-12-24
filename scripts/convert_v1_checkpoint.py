"""Convert a v1 decoder artifact (``torch.save``, ``chakaso-*-checkpoint``) into a v2 model directory.

The v1 artifact is read with v1's own loader (:func:`chakaso.training.nn_checkpoint.load_artifact`), so its
checksum, schema and tokenizer fingerprint are verified exactly as v1 verifies them before a byte is
converted. Tensor names do not change (the native runtime uses the state-dict names), so conversion is a
copy; the tied ``head.weight`` alias is dropped because the native layout stores the matrix once.

Only the rotary ``decoder`` family converts. The measured ``transformer`` family (E2605-E2607) used
``nn.TransformerEncoderLayer`` and a learned position table; it keeps its v1 format and v1 runtime
(docs/v2/PORTING.md).

Usage::

    python scripts/convert_v1_checkpoint.py data/experiments/E2608/decoder/E2608-decoder.pt dist/chakaso-base-v2
    python scripts/convert_v1_checkpoint.py --self-check     # round-trip a freshly initialised v1 artifact
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from chakaso.native import write_model_directory
from chakaso.training.decoder import ChakasoDecoder, DecoderConfig
from chakaso.training.nn_checkpoint import ModelArtifact, load_artifact, save_artifact
from chakaso.training.subword import SubwordVocabulary

ROOT = Path(__file__).resolve().parent.parent


def convert(source: Path, target: Path) -> dict[str, object]:
    artifact = load_artifact(source)
    if not isinstance(artifact.config, DecoderConfig):
        message = f"{source} is a {type(artifact.config).__name__} artifact; only the rotary decoder converts"
        raise SystemExit(message)
    tensors = {
        name: (
            tuple(t.shape),
            t.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes(),
        )
        for name, t in artifact.state.items()
    }
    write_model_directory(
        target,
        config=artifact.config.as_dict(),
        tensors=tensors,
        vocabulary_document=artifact.vocabulary.to_document(),
        tokenizer_fingerprint=artifact.vocabulary.fingerprint,
        step=artifact.step,
        extra_metadata={
            "converted_from": source.name,
            "v1_checksum": artifact.checksum(),
            "corpus_fingerprint": artifact.corpus_fingerprint,
            "run_metadata": json.dumps(dict(artifact.run_metadata), sort_keys=True),
        },
    )
    return {
        "source": str(source),
        "target": str(target),
        "step": artifact.step,
        "parameters": artifact.parameter_count,
        "v1_checksum": artifact.checksum(),
    }


def self_check(binary: Path) -> int:
    """Save a v1 artifact with v1 code, convert it, and score the same text in torch and in Rust."""
    vocabulary = SubwordVocabulary.load(
        ROOT / "experiments" / "E2620" / "vocabulary-4a47f0281c81a9e5.json"
    )
    torch.manual_seed(11)
    model = ChakasoDecoder(
        DecoderConfig(
            vocab_size=vocabulary.size,
            context_length=128,
            d_model=128,
            num_layers=2,
            num_heads=4,
            feedforward_dim=256,
        )
    )
    text = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")[:4000]
    ids = list(vocabulary.encode(text))[:129]
    with torch.no_grad():
        _, loss = model(torch.tensor([ids[:-1]]), torch.tensor([ids[1:]]))
    assert loss is not None
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "v1.pt"
        save_artifact(
            ModelArtifact(
                config=model.config,
                state=model.state_dict(),
                vocabulary=vocabulary,
                corpus_fingerprint="self-check",
                step=3,
            ),
            source,
        )
        report = convert(source, Path(tmp) / "v2")
        (Path(tmp) / "text.txt").write_text(vocabulary.decode(ids), encoding="utf-8")
        native = json.loads(
            subprocess.run(
                [
                    str(binary),
                    "score",
                    "--model",
                    str(Path(tmp) / "v2"),
                    "--text-file",
                    str(Path(tmp) / "text.txt"),
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    report.update({"torch_loss": loss.item(), "native_loss": native["loss_nats"]})
    print(json.dumps(report, indent=2))
    ok = abs(loss.item() - native["loss_nats"]) < 1e-4
    print("CONVERSION", "PASSED" if ok else "FAILED", file=sys.stderr)
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("target", type=Path, nargs="?")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "chakaso-rs")
    arguments = parser.parse_args()
    if arguments.self_check:
        return self_check(arguments.binary)
    if arguments.source is None or arguments.target is None:
        parser.error("source and target are required unless --self-check is given")
    print(json.dumps(convert(arguments.source, arguments.target), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
