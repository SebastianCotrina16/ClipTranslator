from __future__ import annotations

import re
import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

SPLIT_VERSIONS = {
    "dec52a44569a2a25341c4e4d3fee25846eed4f6f0b936278e3a3c900bb99d37c": (
        "733ca544e468b83fc5df4a4998b9842f3ea2cd1acf69f9c0a3cbe3cd23b2bfbe"
    ),
    "81fb60c7daa80fc1123380b98970b320ae233409f0f71a72ed7b9b0d62f40490": (
        "d324d8d025284ff9faed6c97b03869f4a928bb14a4d83a6cc2c713039c3b3b4f"
    ),
}

MAGIC = b"GGUF"
ALIGNMENT = 32
COPY_BYTES = 4 << 20
UINT32, INT32, STRING, ARRAY = 4, 5, 8, 9
SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
F32 = 0
BLOCK_SIZES = {F32: (1, 4), 12: (256, 144), 14: (256, 210)}
DROPPED_FIELDS = re.compile(
    r"\.(vision[._].*|image_token_id|vision_\w+|rope\.mrope_interleaved|ssm\.v_head_reordered)$"
)
SECTION_FIELDS = (".mrope_sections", ".rope.dimension_sections", ".rope.mrope_section")
DRAFT_NAMES = {
    "mtp.fc.weight": "nextn.eh_proj.weight",
    "mtp.norm.weight": "nextn.shared_head_norm.weight",
    "mtp.pre_fc_norm_embedding.weight": "nextn.enorm.weight",
    "mtp.pre_fc_norm_hidden.weight": "nextn.hnorm.weight",
}
DRAFT_PREFIX = "mtp."
DRAFT_LAYER = "mtp.layers.0."
BLOCK_NAME = re.compile(r"blk\.(\d+)\.")

ProgressCallback = Callable[[float], None]


class UnknownModelFormatError(ValueError):
    pass


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    kind: int
    offset: int

    @property
    def size(self) -> int:
        if self.kind not in BLOCK_SIZES:
            raise UnknownModelFormatError(f"unknown tensor type {self.kind}")
        block, stored = BLOCK_SIZES[self.kind]
        count = 1
        for length in self.shape:
            count *= length
        return count // block * stored


@dataclass(frozen=True)
class ModelFile:
    version: int
    fields: dict[str, tuple[int, Any]]
    tensors: list[Tensor]
    data_start: int


def _aligned(size: int) -> int:
    return (size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def _read(source: BinaryIO, layout: str) -> tuple[Any, ...]:
    return struct.unpack(f"<{layout}", source.read(struct.calcsize(f"<{layout}")))


def _read_string(source: BinaryIO) -> bytes:
    return source.read(_read(source, "Q")[0])


def _read_value(source: BinaryIO, kind: int) -> Any:
    if kind == STRING:
        return _read_string(source)
    if kind == ARRAY:
        inner, count = _read(source, "IQ")
        return inner, [_read_value(source, inner) for _ in range(count)]
    return _read(source, SCALARS[kind])[0]


def _packed(kind: int, value: Any) -> bytes:
    if kind == STRING:
        return struct.pack("<Q", len(value)) + value
    if kind == ARRAY:
        inner, items = value
        return struct.pack("<IQ", inner, len(items)) + b"".join(
            _packed(inner, item) for item in items
        )
    return struct.pack(f"<{SCALARS[kind]}", value)


def read_model(source: BinaryIO) -> ModelFile:
    if source.read(4) != MAGIC:
        raise UnknownModelFormatError("not a GGUF file")
    version, tensor_count, field_count = _read(source, "IQQ")
    fields = {}
    for _ in range(field_count):
        name = _read_string(source).decode()
        kind = _read(source, "I")[0]
        fields[name] = (kind, _read_value(source, kind))
    tensors = []
    for _ in range(tensor_count):
        name = _read_string(source).decode()
        shape = _read(source, "Q" * _read(source, "I")[0])
        tensors.append(Tensor(name, shape, *_read(source, "IQ")))
    return ModelFile(version, fields, tensors, _aligned(source.tell()))


def text_fields(fields: dict[str, tuple[int, Any]]) -> dict[str, tuple[int, Any]]:
    architecture = fields["general.architecture"][1].decode()
    kept = {name: entry for name, entry in fields.items() if not DROPPED_FIELDS.search(name)}
    heads = f"{architecture}.attention.head_count_kv"
    if kept[heads][0] == ARRAY:
        kept[heads] = (UINT32, max(kept[heads][1][1]))
    for ending in SECTION_FIELDS:
        inner, sections = kept[architecture + ending][1]
        kept[architecture + ending] = (ARRAY, (inner, [*sections, 0]))
    blocks = f"{architecture}.block_count"
    kept[blocks] = (UINT32, kept[blocks][1] + 1)
    kept[f"{architecture}.nextn_predict_layers"] = (UINT32, 1)
    return dict(sorted(kept.items()))


def text_name(name: str, draft_block: int) -> str | None:
    if name.startswith("v."):
        return None
    if name in DRAFT_NAMES:
        return f"blk.{draft_block}.{DRAFT_NAMES[name]}"
    if name.startswith(DRAFT_LAYER):
        return f"blk.{draft_block}.{name.removeprefix(DRAFT_LAYER)}"
    return f"{name}.bias" if name.endswith(".ssm_dt") else name


def _model_order(name: str) -> tuple[int, int, str]:
    block = BLOCK_NAME.match(name)
    return (0, int(block.group(1)), name) if block else (1, 0, name)


def _layout(model: ModelFile) -> list[tuple[Tensor, Tensor]]:
    architecture = model.fields["general.architecture"][1].decode()
    draft_block = model.fields[f"{architecture}.block_count"][1]
    renamed = [(text_name(tensor.name, draft_block), tensor) for tensor in model.tensors]
    kept = [(name, tensor) for name, tensor in renamed if name is not None]
    placed, offset = [], 0
    for name, tensor in sorted(kept, key=lambda entry: _model_order(entry[0])):
        target = Tensor(name, tensor.shape, tensor.kind, offset)
        placed.append((tensor, target))
        offset += _aligned(target.size)
    return placed


def _header(model: ModelFile, placed: list[tuple[Tensor, Tensor]]) -> bytes:
    fields = text_fields(model.fields)
    parts = [MAGIC, struct.pack("<IQQ", model.version, len(placed), len(fields))]
    for name, (kind, value) in fields.items():
        parts += [_packed(STRING, name.encode()), struct.pack("<I", kind), _packed(kind, value)]
    for _, tensor in placed:
        shape = struct.pack(f"<I{len(tensor.shape)}Q", len(tensor.shape), *tensor.shape)
        place = struct.pack("<IQ", tensor.kind, tensor.offset)
        parts += [_packed(STRING, tensor.name.encode()), shape, place]
    header = b"".join(parts)
    return header.ljust(_aligned(len(header)), b"\0")


def text_only_pieces(path: Path, progress: ProgressCallback | None = None) -> Iterator[bytes]:
    with path.open("rb") as source:
        model = read_model(source)
        placed = _layout(model)
        yield _header(model, placed)
        total = sum(target.size for _, target in placed)
        written = 0
        for tensor, target in placed:
            source.seek(model.data_start + tensor.offset)
            if tensor.name.startswith(DRAFT_PREFIX) and tensor.kind == F32:
                yield (np.frombuffer(source.read(tensor.size), "<f4") + np.float32(1)).tobytes()
            else:
                left = tensor.size
                while left:
                    piece = source.read(min(left, COPY_BYTES))
                    if not piece:
                        raise UnknownModelFormatError("the file ends too soon")
                    left -= len(piece)
                    yield piece
            yield b"\0" * (_aligned(target.size) - target.size)
            written += target.size
            if progress is not None:
                progress(written / total)
