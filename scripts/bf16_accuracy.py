"""How far the bf16 AMX GEMM moves a training step from float32, measured against PyTorch's own bf16.

From one set of torch-initialized weights (v1's ChakasoDecoder at the reference configuration) and one batch, it
computes the loss and every gradient four ways and compares each with PyTorch float32:

* native float32      ``chakaso-rs --precision fp32 debug-grads`` (the parity path; expect about 1e-6)
* native bf16         ``chakaso-rs --precision bf16 debug-grads`` (AMX, ADR-0059)
* PyTorch bf16        ``torch.autocast("cpu", dtype=torch.bfloat16)``, PyTorch's mixed-precision mode on CPU, as
                      the yardstick for what bf16 costs
* native bf16 against PyTorch bf16, to see whether the two bf16 modes agree with each other

For each it reports the loss difference, the relative L2 error and cosine similarity of the whole gradient
vector, and the worst per-tensor relative error. Exits 1 if the native bf16 gradient's cosine similarity with
float32 is below 0.999 or its relative error is more than twice PyTorch bf16's.

    python scripts/bf16_accuracy.py --report docs/v2/data/bf16-accuracy-2026-12-25.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from chakaso.native import read_safetensors, write_safetensors
from chakaso.training.decoder import ChakasoDecoder, DecoderConfig
from chakaso.training.subword import SubwordVocabulary

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_parity import VOCABULARY, write_v1_model

ROOT = Path(__file__).resolve().parent.parent


def _bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes()


def torch_gradients(
    model: ChakasoDecoder, ids: torch.Tensor, targets: torch.Tensor, *, bf16: bool
) -> tuple[float, dict[str, torch.Tensor]]:
    model.zero_grad()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        _, loss = model(ids, targets)
    assert loss is not None
    loss.float().backward()
    grads = {
        n: p.grad.detach().float().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return loss.item(), grads


def native_gradients(
    binary: Path, work: Path, precision: str
) -> tuple[float, dict[str, torch.Tensor]]:
    out = work / f"grads-{precision}.safetensors"
    subprocess.run(
        [
            str(binary),
            "--precision",
            precision,
            "debug-grads",
            "--model",
            str(work / "model"),
            "--batch",
            str(work / "batch.safetensors"),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    st = read_safetensors(out)
    grads = {
        name: torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(shape)
        for name, (shape, data) in st.tensors.items()
        if name != "loss"
    }
    loss = torch.frombuffer(bytearray(st.tensors["loss"][1]), dtype=torch.float32)[0].item()
    return loss, grads


def compare(
    loss: float, grads: dict[str, torch.Tensor], ref_loss: float, ref: dict[str, torch.Tensor]
) -> dict[str, object]:
    names = [n for n in ref if n in grads]
    a = torch.cat([grads[n].flatten() for n in names]).double()
    b = torch.cat([ref[n].flatten() for n in names]).double()
    worst = max(((grads[n] - ref[n]).norm() / (ref[n].norm() + 1e-30)).item() for n in names)
    worst_name = max(
        names, key=lambda n: ((grads[n] - ref[n]).norm() / (ref[n].norm() + 1e-30)).item()
    )
    return {
        "loss": loss,
        "loss_abs_diff": abs(loss - ref_loss),
        "gradient_relative_l2_error": ((a - b).norm() / b.norm()).item(),
        "gradient_cosine_similarity": torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
        "worst_tensor_relative_l2_error": worst,
        "worst_tensor": worst_name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "chakaso-rs")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "bf16-accuracy")
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    work = arguments.work_dir
    work.mkdir(parents=True, exist_ok=True)
    host = json.loads(
        subprocess.run(
            [str(arguments.binary), "hw"], check=True, capture_output=True, text=True
        ).stdout
    )
    if not host.get("bf16_amx_available"):
        print("AMX-BF16 is not available on this machine; nothing to measure", file=sys.stderr)
        return 0

    torch.manual_seed(7)
    vocabulary = SubwordVocabulary.load(VOCABULARY)
    config = DecoderConfig(
        vocab_size=vocabulary.size,
        context_length=256,
        d_model=256,
        num_layers=4,
        num_heads=8,
        feedforward_dim=640,
    )
    model = ChakasoDecoder(config)
    write_v1_model(work / "model", model, vocabulary)
    generator = torch.Generator().manual_seed(5)
    ids = torch.randint(0, config.vocab_size, (8, 256), generator=generator)
    targets = torch.randint(0, config.vocab_size, (8, 256), generator=generator)
    write_safetensors(
        work / "batch.safetensors",
        [
            ("input_ids", (8, 256), _bytes(ids.float())),
            ("targets", (8, 256), _bytes(targets.float())),
        ],
        {},
    )

    ref_loss, ref = torch_gradients(model, ids, targets, bf16=False)
    torch_bf16_loss, torch_bf16 = torch_gradients(model, ids, targets, bf16=True)
    fp32_loss, fp32 = native_gradients(arguments.binary, work, "fp32")
    bf16_loss, bf16 = native_gradients(arguments.binary, work, "bf16")
    report = {
        "torch": torch.__version__,
        "batch": [8, 256],
        "configuration": config.as_dict(),
        "reference": "PyTorch float32 loss and gradients",
        "native_fp32": compare(fp32_loss, fp32, ref_loss, ref),
        "native_bf16_amx": compare(bf16_loss, bf16, ref_loss, ref),
        "pytorch_bf16_autocast": compare(torch_bf16_loss, torch_bf16, ref_loss, ref),
        "native_bf16_vs_pytorch_bf16": compare(bf16_loss, bf16, torch_bf16_loss, torch_bf16),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if arguments.report:
        arguments.report.write_text(text + "\n", encoding="utf-8")
    native = report["native_bf16_amx"]
    yardstick = report["pytorch_bf16_autocast"]
    ok = (
        native["gradient_cosine_similarity"] >= 0.999
        and native["gradient_relative_l2_error"] <= 2 * yardstick["gradient_relative_l2_error"]
    )
    print("BF16 ACCURACY", "WITHIN BOUNDS" if ok else "OUT OF BOUNDS", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
