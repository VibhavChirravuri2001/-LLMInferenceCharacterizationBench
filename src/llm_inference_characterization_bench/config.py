"""Configuration models for benchmark sweeps."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass(slots=True)
class SweepConfig:
    """Defines the parameter grid for a benchmark run."""

    runtimes: list[str]
    batch_sizes: list[int]
    input_lengths: list[int]
    concurrencies: list[int]
    requests_per_point: int = 200
    seed: int = 7

    def __post_init__(self) -> None:
        self.runtimes = _sorted_unique_positive(self.runtimes, allow_text=True)
        self.batch_sizes = _sorted_unique_positive(self.batch_sizes)
        self.input_lengths = _sorted_unique_positive(self.input_lengths)
        self.concurrencies = _sorted_unique_positive(self.concurrencies)
        if self.requests_per_point <= 0:
            raise ValueError("requests_per_point must be positive.")

    @classmethod
    def from_json(cls, path: str | Path) -> "SweepConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def to_dict(self) -> dict[str, object]:
        return {
            "runtimes": self.runtimes,
            "batch_sizes": self.batch_sizes,
            "input_lengths": self.input_lengths,
            "concurrencies": self.concurrencies,
            "requests_per_point": self.requests_per_point,
            "seed": self.seed,
        }


@dataclass(slots=True)
class BenchmarkMatrix:
    """Expanded benchmark sweep points."""

    runtimes: list[str] = field(default_factory=list)
    batch_sizes: list[int] = field(default_factory=list)
    input_lengths: list[int] = field(default_factory=list)
    concurrencies: list[int] = field(default_factory=list)

    @classmethod
    def from_config(cls, config: SweepConfig) -> "BenchmarkMatrix":
        return cls(
            runtimes=list(config.runtimes),
            batch_sizes=list(config.batch_sizes),
            input_lengths=list(config.input_lengths),
            concurrencies=list(config.concurrencies),
        )


def _sorted_unique_positive(
    values: list[int] | list[str],
    *,
    allow_text: bool = False,
) -> list[int] | list[str]:
    if not values:
        raise ValueError("Sweep dimensions cannot be empty.")
    cleaned = sorted(set(values))
    if allow_text:
        if any(not isinstance(value, str) or not value.strip() for value in cleaned):
            raise ValueError("Runtime names must be non-empty strings.")
        return cleaned
    if any(not isinstance(value, int) or value <= 0 for value in cleaned):
        raise ValueError("Sweep values must be positive integers.")
    return cleaned
