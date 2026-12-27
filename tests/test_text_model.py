from __future__ import annotations

import hashlib
import io
import json
import struct
from collections import namedtuple
from pathlib import Path

import httpx
import numpy as np
import pytest

from app.infrastructure.llm import ollama
from app.infrastructure.llm.ollama import OllamaModel
from app.infrastructure.llm.text_model import (
    ARRAY,
    F32,
    INT32,
    STRING,
    UINT32,
    _packed,
    read_model,
    text_only_pieces,
)
from tests.test_gpu_layers import FakeOllama

FIELDS = {
    "general.architecture": (STRING, b"qwen35"),
    "qwen35.attention.head_count_kv": (ARRAY, (UINT32, [0, 0, 4])),
    "qwen35.block_count": (UINT32, 11),
    "qwen35.mrope_sections": (ARRAY, (INT32, [11, 11, 10])),
    "qwen35.rope.dimension_sections": (ARRAY, (INT32, [11, 11, 10])),
    "qwen35.rope.mrope_section": (ARRAY, (INT32, [11, 11, 10])),
    "qwen35.vision.block_count": (UINT32, 27),
    "qwen35.vision_start_token_id": (UINT32, 7),
}
TENSORS = {
    "blk.10.ssm_dt": [1.0, 2.0],
    "blk.2.attn_norm.weight": [3.0],
    "mtp.norm.weight": [0.5],
    "mtp.layers.0.attn_norm.weight": [1.5],
    "output.weight": [4.0],
    "v.patch_embed.weight": [9.0, 9.0],
}


def old_model(path: Path) -> Path:
    header = [b"GGUF", struct.pack("<IQQ", 3, len(TENSORS), len(FIELDS))]
    for name, (kind, value) in FIELDS.items():
        header += [_packed(STRING, name.encode()), struct.pack("<I", kind), _packed(kind, value)]
    data = b""
    for name, values in TENSORS.items():
        place = struct.pack("<IQIQ", 1, len(values), F32, len(data))
        header += [_packed(STRING, name.encode()), place]
        data += np.array(values, "<f4").tobytes().ljust(32, b"\0")
    joined = b"".join(header)
    path.write_bytes(joined.ljust((len(joined) + 31) // 32 * 32, b"\0") + data)
    return path


def test_the_text_part_keeps_the_weights_without_the_vision(tmp_path: Path) -> None:
    progress: list[float] = []
    content = b"".join(text_only_pieces(old_model(tmp_path / "old"), progress.append))
    model = read_model(io.BytesIO(content))
    values = {
        tensor.name: np.frombuffer(
            content, "<f4", tensor.shape[0], model.data_start + tensor.offset
        ).tolist()
        for tensor in model.tensors
    }
    assert list(values.items()) == [
        ("blk.2.attn_norm.weight", [3.0]),
        ("blk.10.ssm_dt.bias", [1.0, 2.0]),
        ("blk.11.attn_norm.weight", [2.5]),
        ("blk.11.nextn.shared_head_norm.weight", [1.5]),
        ("output.weight", [4.0]),
    ]
    assert model.fields["qwen35.block_count"] == (UINT32, 12)
    assert model.fields["qwen35.nextn_predict_layers"] == (UINT32, 1)
    assert model.fields["qwen35.attention.head_count_kv"] == (UINT32, 4)
    assert model.fields["qwen35.mrope_sections"] == (ARRAY, (INT32, [11, 11, 10, 0]))
    assert not any("vision" in name for name in model.fields)
    assert progress[-1] == 1.0


class OldFormatOllama(FakeOllama):
    def __init__(self, source: Path, old: str) -> None:
        super().__init__([old])
        self.source = source
        self.stored: set[str] = set()
        self.uploads = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.startswith("/api/blobs/sha256:"):
            digest = path.rsplit(":", 1)[-1]
            if request.method == "HEAD":
                return httpx.Response(200 if digest in self.stored else 404)
            self.uploads += 1
            if hashlib.sha256(request.read()).hexdigest() != digest:
                return httpx.Response(400, json={"error": "digest mismatch"})
            self.stored.add(digest)
            return httpx.Response(201)
        if path == "/api/create":
            digest = json.loads(request.content)["files"]["model.gguf"]
            self.made = digest.removeprefix("sha256:")
        response = super().__call__(request)
        if path == "/api/show":
            details = response.json()
            created = b"cliptranslator/" in request.content
            digest = self.made if created else self.blobs[0]
            folder = self.source.parent.as_posix()
            details["modelfile"] = f"FROM {folder}/sha256-{digest}"
            return httpx.Response(200, json=details)
        return response


@pytest.fixture
def old_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> OldFormatOllama:
    content = old_model(tmp_path / "old").read_bytes()
    old = hashlib.sha256(content).hexdigest()
    source = tmp_path / f"sha256-{old}"
    source.write_bytes(content)
    wanted = hashlib.sha256(b"".join(text_only_pieces(source))).hexdigest()
    monkeypatch.setattr(ollama, "SPLIT_VERSIONS", {old: wanted})
    monkeypatch.setattr(ollama, "free_vram_mb", lambda: 4400)
    return OldFormatOllama(source, old)


def used_model(server: OldFormatOllama) -> str:
    model = OllamaModel("qwen3.5:9b")
    model._client = httpx.Client(transport=httpx.MockTransport(server))
    model.prepare()
    model.complete("system", "user", {})
    return server.chats[-1]["model"]


def test_an_old_download_is_prepared_once(old_server: OldFormatOllama) -> None:
    assert used_model(old_server) == "cliptranslator/qwen3.5:9b"
    assert used_model(old_server) == "cliptranslator/qwen3.5:9b"
    assert old_server.uploads == 1
    assert "num_gpu" in old_server.chats[-1]["options"]


def test_a_text_part_that_is_not_identical_is_rejected(
    old_server: OldFormatOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ollama, "SPLIT_VERSIONS", {old_server.blobs[0]: "0" * 64})
    assert used_model(old_server) == "qwen3.5:9b"
    assert old_server.created == []


def test_a_full_disk_leaves_the_model_as_it_is(
    old_server: OldFormatOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = namedtuple("usage", "total used free")(1, 1, 0)
    monkeypatch.setattr(ollama.shutil, "disk_usage", lambda folder: usage)
    assert used_model(old_server) == "qwen3.5:9b"
    assert old_server.uploads == 0
