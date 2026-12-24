"""The Python side of the v2 native runtime: model directories, and the bindings when they are built.

Chakaso v2 moves the model's heavy computation — training, inference, the key/value cache, tokenizer fitting
and encoding — to Rust over C++ kernels (``native/``, [ADR-0054](../../docs/decisions/ADR-0054-native-core-rust-and-cpp.md)).
Python stays the library and research layer. This module is the seam between the two:

* :func:`write_model_directory` / :func:`read_safetensors` read and write the v2 model directory
  (``model.safetensors`` + ``vocabulary.json``, [ADR-0055](../../docs/decisions/ADR-0055-safetensors-model-directory.md))
  with the standard library alone, so a v1 checkpoint converts without the native build and a v2 model loads
  into the v1 torch decoder without the safetensors package.
* :func:`bindings` returns the compiled ``chakaso_native`` module (``maturin develop -m
  native/crates/chakaso-py/Cargo.toml``), or raises a named error when it is absent — never a silent
  fallback to the Python path.

Standard library only: ``import chakaso.native`` must stay as cheap as ``import chakaso`` (ADR-0034's rule).
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from chakaso.core.errors import ChakasoError

__all__ = [
    "MODEL_FORMAT",
    "NativeUnavailableError",
    "SafeTensors",
    "bindings",
    "decoder_tensor_names",
    "read_safetensors",
    "write_model_directory",
    "write_safetensors",
]

#: The ``format`` a v2 model directory's metadata declares (crates/chakaso-core/src/checkpoint.rs).
MODEL_FORMAT = "chakaso-v2/decoder-safetensors/1"


class NativeUnavailableError(ChakasoError, ImportError):
    """The compiled ``chakaso_native`` extension is not installed."""


def bindings() -> ModuleType:
    """The compiled extension, or a named error saying how to build it."""
    try:
        import chakaso_native  # type: ignore[import-not-found,import-untyped,unused-ignore]
    except ImportError as exc:
        message = (
            "chakaso_native is not built; run `pip install maturin && maturin develop --release "
            "-m native/crates/chakaso-py/Cargo.toml` (docs/v2/BUILDING.md)"
        )
        raise NativeUnavailableError(message) from exc
    module: ModuleType = chakaso_native
    return module


@dataclass(frozen=True, slots=True)
class SafeTensors:
    """A parsed safetensors file: string metadata and float32 tensors as (shape, little-endian bytes)."""

    metadata: Mapping[str, str]
    tensors: Mapping[str, tuple[tuple[int, ...], bytes]]


def write_safetensors(
    path: Path, tensors: Sequence[tuple[str, Sequence[int], bytes]], metadata: Mapping[str, str]
) -> None:
    """Write float32 tensors (raw little-endian bytes) with string metadata, staged then renamed."""
    header: dict[str, Any] = {"__metadata__": dict(metadata)}
    offset = 0
    for name, shape, data in tensors:
        count = 1
        for dim in shape:
            count *= int(dim)
        if len(data) != 4 * count:
            message = f"{name}: shape {list(shape)} needs {4 * count} bytes, got {len(data)}"
            raise ValueError(message)
        header[name] = {
            "dtype": "F32",
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    staged = Path(path).with_suffix(".safetensors.partial")
    with staged.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for _, _, data in tensors:
            handle.write(data)
    staged.replace(path)


def read_safetensors(path: Path) -> SafeTensors:
    """Read a float32 safetensors file written by either implementation."""
    raw = Path(path).read_bytes()
    (length,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + length])
    body = raw[8 + length :]
    metadata = header.pop("__metadata__", {})
    tensors: dict[str, tuple[tuple[int, ...], bytes]] = {}
    for name, entry in header.items():
        if entry["dtype"] != "F32":
            message = f"{name}: only F32 tensors are supported, got {entry['dtype']}"
            raise ValueError(message)
        start, end = entry["data_offsets"]
        tensors[name] = (tuple(entry["shape"]), body[start:end])
    return SafeTensors(metadata=metadata, tensors=tensors)


def decoder_tensor_names(config: Mapping[str, Any]) -> list[str]:
    """State-dict names of a ``ChakasoDecoder`` in the order the native runtime stores them."""
    names = ["token_embedding.weight"]
    for layer in range(int(config["num_layers"])):
        prefix = f"blocks.{layer}."
        names += [
            prefix + suffix
            for suffix in (
                "attention_norm.weight",
                "attention.query.weight",
                "attention.key.weight",
                "attention.value.weight",
                "attention.output.weight",
                "feedforward_norm.weight",
                "feedforward.up.weight",
                "feedforward.up.bias",
                "feedforward.down.weight",
                "feedforward.down.bias",
            )
        ]
    names.append("final_norm.weight")
    if not config.get("tie_embeddings", True):
        names.append("head.weight")
    return names


def write_model_directory(
    directory: Path,
    *,
    config: Mapping[str, Any],
    tensors: Mapping[str, tuple[Sequence[int], bytes]],
    vocabulary_document: Mapping[str, Any],
    tokenizer_fingerprint: str,
    step: int = 0,
    extra_metadata: Mapping[str, str] | None = None,
) -> None:
    """Write a v2 model directory the native runtime loads (``chakaso-rs generate --model DIR``).

    ``tensors`` maps every state-dict name to ``(shape, float32 little-endian bytes)``; a tied head
    (``head.weight`` equal to the embedding) is dropped, as the native layout stores it once.
    """
    names = decoder_tensor_names(config)
    missing = [name for name in names if name not in tensors]
    if missing:
        message = f"the state dict lacks {missing}"
        raise ValueError(message)
    digest = hashlib.sha256()
    ordered: list[tuple[str, Sequence[int], bytes]] = []
    parameters = 0
    for name in names:
        shape, data = tensors[name]
        digest.update(data)
        ordered.append((name, shape, data))
        parameters += len(data) // 4
    metadata = dict(extra_metadata or {})
    metadata.update(
        {
            "format": MODEL_FORMAT,
            "config": json.dumps(dict(config), separators=(",", ":")),
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "step": str(step),
            "parameter_count": str(parameters),
            "weights_sha256": digest.hexdigest(),
        }
    )
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    write_safetensors(target / "model.safetensors", ordered, metadata)
    (target / "vocabulary.json").write_text(
        json.dumps(dict(vocabulary_document), sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
