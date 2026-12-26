from __future__ import annotations

from dataclasses import dataclass

MB = 1 << 20
BASE_CONTEXT = 4096
BLOCK_SHARE = 0.76
OUTPUT_SHARE = 0.1
RUNTIME_MB = 750
CONTEXT_MB_PER_TOKEN = 0.06
EXTRA_LAYERS = 1


@dataclass(frozen=True)
class ModelShape:
    size_mb: float
    blocks: int

    @property
    def layer_mb(self) -> float:
        return self.size_mb * BLOCK_SHARE / self.blocks

    def fixed_mb(self, context: int) -> float:
        extra = max(context - BASE_CONTEXT, 0) * CONTEXT_MB_PER_TOKEN
        return self.size_mb * OUTPUT_SHARE + RUNTIME_MB + extra

    def needed_mb(self, context: int) -> float:
        return self.fixed_mb(context) + self.layer_mb * (self.blocks + EXTRA_LAYERS)


def layers_that_fit(shape: ModelShape, free_mb: float, reserve_mb: float, context: int) -> int:
    room = free_mb - reserve_mb - shape.fixed_mb(context)
    return min(max(int(room / shape.layer_mb), 0), shape.blocks + EXTRA_LAYERS)
