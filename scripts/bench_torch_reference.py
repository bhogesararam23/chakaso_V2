"""The PyTorch side of docs/v2/PERFORMANCE.md: v1's decoder at the reference size, on this machine.

Training (forward, backward, clip, AdamW) at batch 32 x 256, in float32 or (``--bf16``) under bfloat16 autocast,
then cached prefill and decode with v1's own
``KeyValueCache``: the same workload ``chakaso-rs bench --batch-size 32`` runs natively. Random weights and
tokens; this measures the runtime, not a model.

    python scripts/bench_torch_reference.py --repeats 3
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from chakaso.training.decoder import ChakasoDecoder, DecoderConfig, KeyValueCache


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="train under torch.autocast('cpu', dtype=torch.bfloat16), PyTorch's mixed precision on CPU",
    )
    arguments = parser.parse_args()
    torch.manual_seed(0)
    config = DecoderConfig(
        vocab_size=4096,
        context_length=256,
        d_model=256,
        num_layers=4,
        num_heads=8,
        feedforward_dim=640,
    )
    model = ChakasoDecoder(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    ids = torch.randint(0, 4096, (arguments.batch_size, 256))
    targets = torch.randint(0, 4096, (arguments.batch_size, 256))

    def step() -> None:
        optimizer.zero_grad()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=arguments.bf16):
            _, loss = model(ids, targets)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    step()
    for _ in range(arguments.repeats):
        began = time.perf_counter()
        for _ in range(3):
            step()
        train = 3 * arguments.batch_size * 256 / (time.perf_counter() - began)
        model.eval()
        with torch.no_grad():
            cache = KeyValueCache(config.num_layers)
            began = time.perf_counter()
            model(ids[:1, :128], cache=cache)
            prefill = 128 / (time.perf_counter() - began)
            began = time.perf_counter()
            for i in range(128):
                model(ids[:1, 128 + i : 129 + i], cache=cache)
            decode = 128 / (time.perf_counter() - began)
        model.train()
        print(
            json.dumps(
                {
                    "torch": torch.__version__,
                    "autocast_bf16": arguments.bf16,
                    "threads": torch.get_num_threads(),
                    "train_tokens_per_second": train,
                    "prefill_tokens_per_second": prefill,
                    "decode_tokens_per_second": decode,
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
