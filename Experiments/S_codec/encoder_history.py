"""Disk-backed worker-only raw encoder history for one measured experiment case."""

from __future__ import annotations

from pathlib import Path

import torch


class RawEncoderHistory:
    """A bounded per-client float32 ring produced by trace replay and consumed by measured codecs."""

    def __init__(self, directory: Path, *, capacity: int, vector_size: int, client_ids: tuple[int, ...]) -> None:
        assert capacity > 0 and vector_size > 0
        self.capacity: int = capacity
        self.vector_size: int = vector_size
        self.client_ids: frozenset[int] = frozenset(client_ids)
        self._rows: dict[int, torch.Tensor] = {
            client_id: torch.from_file(
                str(directory / f"client{client_id}.f32"), shared=True,
                size=capacity * vector_size, dtype=torch.float32,
            ).view(capacity, vector_size)
            for client_id in client_ids
        }
        self._count: dict[int, int] = dict.fromkeys(client_ids, 0)

    def commit(self, client_id: int, raw_delta: torch.Tensor) -> None:
        """Append one raw trace vector, replacing the oldest row once the ring is full."""
        assert client_id in self._rows, f"Raw encoder history does not track client {client_id}."
        assert raw_delta.dtype == torch.float32
        assert raw_delta.ndim == 1
        assert raw_delta.numel() == self.vector_size
        position = self._count[client_id] % self.capacity
        self._rows[client_id][position].copy_(raw_delta.detach().to(device="cpu"))
        self._count[client_id] += 1

    def latest(self, client_id: int, count: int) -> tuple[torch.Tensor, ...]:
        """Return count strictly prior raw vectors in chronological order as CPU views."""
        assert client_id in self._rows, f"Raw encoder history does not track client {client_id}."
        assert 0 <= count <= self.capacity
        available = min(self._count[client_id], count)
        assert available == count, (
            f"Client {client_id} has {available} raw history vectors; {count} are required."
        )
        end = self._count[client_id] % self.capacity
        start = (end - count) % self.capacity
        return tuple(self._rows[client_id][(start + offset) % self.capacity] for offset in range(count))
