"""Result models for benchmark sweeps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass(frozen=True, slots=True)
class BenchmarkResultPoint:
    runtime: str
    backend: str
    serving_mode: str
    batch_size: int
    effective_batch_size: int
    input_length: int
    concurrency: int
    requests: int
    p50_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    throughput_rps: float
    avg_memory_mb: float
    peak_memory_mb: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class BenchmarkResultSet:
    results: list[BenchmarkResultPoint]

    @classmethod
    def from_json(cls, path: str | Path) -> "BenchmarkResultSet":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            results=[BenchmarkResultPoint(**item) for item in payload["results"]],
        )

    def to_dict(self) -> dict[str, object]:
        return {"results": [result.to_dict() for result in self.results]}

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2),
            encoding="utf-8",
        )
