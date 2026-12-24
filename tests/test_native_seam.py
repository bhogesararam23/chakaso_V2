"""The Python seam to the v2 native core (`chakaso.native`), in the dependency-free matrix.

The module is standard library only, so these run everywhere: safetensors round trip, the decoder's tensor
order, model-directory metadata, and the named error when the compiled extension is absent.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import pytest

from chakaso.native import (
    MODEL_FORMAT,
    NativeUnavailableError,
    bindings,
    decoder_tensor_names,
    read_safetensors,
    write_model_directory,
    write_safetensors,
)

CONFIG = {
    "vocab_size": 4,
    "context_length": 8,
    "d_model": 2,
    "num_layers": 1,
    "num_heads": 1,
    "feedforward_dim": 2,
}


def _floats(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def test_safetensors_round_trip_keeps_metadata_shapes_and_bytes(tmp_path: Path) -> None:
    path = tmp_path / "t.safetensors"
    write_safetensors(
        path, [("a", (2, 2), _floats(1, 2, 3, 4)), ("b", (1,), _floats(5))], {"k": "v"}
    )
    raw = path.read_bytes()
    (length,) = struct.unpack("<Q", raw[:8])
    assert length % 8 == 0, "the header is padded to 8 bytes, as the format requires"
    parsed = read_safetensors(path)
    assert parsed.metadata == {"k": "v"}
    assert parsed.tensors["a"] == ((2, 2), _floats(1, 2, 3, 4))
    assert parsed.tensors["b"] == ((1,), _floats(5))


def test_a_tensor_whose_bytes_disagree_with_its_shape_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs 16 bytes"):
        write_safetensors(tmp_path / "t.safetensors", [("a", (2, 2), _floats(1, 2, 3))], {})


def test_decoder_tensor_names_follow_the_state_dict_and_drop_a_tied_head() -> None:
    names = decoder_tensor_names(CONFIG)
    assert names[0] == "token_embedding.weight"
    assert names[1:3] == ["blocks.0.attention_norm.weight", "blocks.0.attention.query.weight"]
    assert names[-1] == "final_norm.weight"
    assert len(names) == 1 + 10 + 1
    assert decoder_tensor_names({**CONFIG, "tie_embeddings": False})[-1] == "head.weight"


def test_a_model_directory_carries_the_format_config_and_a_weights_digest(tmp_path: Path) -> None:
    names = decoder_tensor_names(CONFIG)
    tensors = {name: ((1,), _floats(float(i))) for i, name in enumerate(names)}
    write_model_directory(
        tmp_path,
        config=CONFIG,
        tensors=tensors,
        vocabulary_document={"schema_version": "x"},
        tokenizer_fingerprint="0123456789abcdef",
        step=5,
    )
    stored = read_safetensors(tmp_path / "model.safetensors")
    assert stored.metadata["format"] == MODEL_FORMAT
    assert json.loads(stored.metadata["config"]) == CONFIG
    assert stored.metadata["step"] == "5"
    expected = hashlib.sha256(b"".join(tensors[name][1] for name in names)).hexdigest()
    assert stored.metadata["weights_sha256"] == expected
    assert json.loads((tmp_path / "vocabulary.json").read_text(encoding="utf-8")) == {
        "schema_version": "x"
    }


def test_a_missing_tensor_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="lacks"):
        write_model_directory(
            tmp_path / "m",
            config=CONFIG,
            tensors={},
            vocabulary_document={},
            tokenizer_fingerprint="f",
        )
    assert not (tmp_path / "m").exists()


def test_an_absent_extension_is_a_named_error_not_a_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "chakaso_native", None)
    with pytest.raises(NativeUnavailableError, match="maturin"):
        bindings()
