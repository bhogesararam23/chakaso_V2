# Building and running the native core

## Requirements

* Rust 1.75 or newer (`rustup`), with Cargo.
* A C++17 compiler: GCC 9+, Clang 10+ or MSVC 2019+. The build script uses the `cc` crate, which finds it.
* For the Python extension: Python 3.11+ and `maturin` 1.7+.
* For the parity scripts: v1's `[nn]` extra (`torch>=2.6`).

## Build

```bash
cargo build --release                 # target/release/chakaso-rs
cargo test --release                  # kernels, tokenizer, gradient check, cache equivalence
CHAKASO_PORTABLE=1 cargo build --release   # no -march=native: a binary that runs on any x86-64
```

The kernels compile with `-O3 -march=native` by default, so the micro-kernel uses the widest vector unit the
build machine has (AVX-512 here, AVX2 on most laptops, NEON on ARM). `chakaso-rs describe` and `bench` print the
flags a binary was built with.

Python extension:

```bash
pip install maturin
maturin build --release -m native/crates/chakaso-py/Cargo.toml -o dist/
pip install dist/chakaso_native-*.whl
python -c "from chakaso.native import bindings; print(bindings().build_info())"
```

(`maturin develop` works too, inside a virtual environment.)

## Use

```bash
# fit a vocabulary (format-compatible with chakaso.training.subword)
chakaso-rs tokenizer-train --input corpus/ --exts md,txt --vocab-size 4096 --output vocab.json

# train from random initialization: documents split by name, a vocabulary fitted on the training split
# when --vocab is not given, validation every --eval-every steps, best/ and final/ model directories
chakaso-rs train --corpus corpus/ --preset reference-gqa --steps 1000 --batch-size 32 \
    --document-masking --out runs/r1
chakaso-rs train ... --out runs/r1 --resume            # continue from runs/r1/final

chakaso-rs generate --model runs/r1/best --prompt "The model" --max-new-tokens 80 \
    --temperature 0.8 --top-k 50 --seed 1 --kv int8
chakaso-rs score    --model runs/r1/best --text-file held-out.txt
chakaso-rs describe --model runs/r1/best
chakaso-rs bench    --preset reference --batch-size 32
chakaso-rs kv-plan  --preset reference-gqa --context 4096 --batch 8 --weights bf16 --kv int8 --device gpu
chakaso-rs kv-plan  --model-config cfg.json --device nvidia-h100-sxm --json   # one device, machine-readable
chakaso-rs hw                                          # CPU extensions (AVX-512, AMX, SVE...), selected GEMM build
chakaso-rs --threads 2 train ...                       # bound the worker pool
```

From Python:

```python
import json
from chakaso.native import bindings

native = bindings()
tok = native.Tokenizer.load("experiments/E2620/vocabulary-4a47f0281c81a9e5.json")
ids = tok.encode_batch(["first document", "second document"])  # every core, GIL released
model = native.Model.load("runs/r1/best")
result = json.loads(
    model.generate("The model", max_new_tokens=40, temperature=0.8, top_k=50, seed=1)
)
print(result["text"])
nats, positions = model.score("held-out text ...")
```

Converting a v1 decoder artifact:

```bash
python scripts/convert_v1_checkpoint.py data/experiments/E2608/decoder/E2608-decoder.pt dist/chakaso-base-v2
python scripts/convert_v1_checkpoint.py --self-check
```

Checking the port against v1:

```bash
python scripts/native_parity.py --work-dir data/parity --report data/parity/report.json
```

## Instruction sets

On x86-64 the GEMM is built for AVX-512, AVX2+FMA and SSE2 and chosen at run time, so `CHAKASO_PORTABLE=1`
binaries still use AVX-512 on servers. `CHAKASO_ISA=generic|avx2|avx512` forces one (a CPU that lacks it keeps
the automatic choice). MSVC builds have only the baseline. On AArch64 there is one build (NEON; `-march=native`
unless portable).

## Profiling

`CHAKASO_PROFILE=1` prints per-section forward-pass times, and
`cargo run --release -p chakaso-core --example profile` breaks down a reference training step.
