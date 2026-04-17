"""Analysis helpers for benchmark results."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from .results import BenchmarkResultPoint, BenchmarkResultSet


@dataclass(frozen=True, slots=True)
class RuntimeSummary:
    runtime: str
    backend: str
    serving_mode: str
    samples: int
    best_throughput_rps: float
    best_p95_latency_ms: float
    best_peak_memory_mb: float
    mean_p95_latency_ms: float
    mean_throughput_rps: float


@dataclass(frozen=True, slots=True)
class ScenarioComparison:
    batch_size: int
    input_length: int
    concurrency: int
    winners: dict[str, str]


def summarize_by_runtime(result_set: BenchmarkResultSet) -> list[RuntimeSummary]:
    grouped: dict[str, list[BenchmarkResultPoint]] = {}
    for result in result_set.results:
        grouped.setdefault(result.runtime, []).append(result)

    summaries: list[RuntimeSummary] = []
    for runtime, points in sorted(grouped.items()):
        reference = points[0]
        summaries.append(
            RuntimeSummary(
                runtime=runtime,
                backend=reference.backend,
                serving_mode=reference.serving_mode,
                samples=len(points),
                best_throughput_rps=max(point.throughput_rps for point in points),
                best_p95_latency_ms=min(point.p95_latency_ms for point in points),
                best_peak_memory_mb=min(point.peak_memory_mb for point in points),
                mean_p95_latency_ms=round(mean(point.p95_latency_ms for point in points), 3),
                mean_throughput_rps=round(mean(point.throughput_rps for point in points), 3),
            )
        )
    return summaries


def filter_results(
    result_set: BenchmarkResultSet,
    *,
    batch_size: int | None = None,
    input_length: int | None = None,
    concurrency: int | None = None,
) -> list[BenchmarkResultPoint]:
    matches = result_set.results
    if batch_size is not None:
        matches = [point for point in matches if point.batch_size == batch_size]
    if input_length is not None:
        matches = [point for point in matches if point.input_length == input_length]
    if concurrency is not None:
        matches = [point for point in matches if point.concurrency == concurrency]
    return matches


def compare_scenario(
    result_set: BenchmarkResultSet,
    *,
    batch_size: int,
    input_length: int,
    concurrency: int,
) -> ScenarioComparison:
    points = filter_results(
        result_set,
        batch_size=batch_size,
        input_length=input_length,
        concurrency=concurrency,
    )
    if not points:
        raise ValueError("No benchmark results match the requested scenario.")

    winners = {
        "throughput": max(points, key=lambda item: item.throughput_rps).runtime,
        "p95_latency": min(points, key=lambda item: item.p95_latency_ms).runtime,
        "peak_memory": min(points, key=lambda item: item.peak_memory_mb).runtime,
    }
    return ScenarioComparison(
        batch_size=batch_size,
        input_length=input_length,
        concurrency=concurrency,
        winners=winners,
    )


def rank_points(
    result_set: BenchmarkResultSet,
    *,
    metric: str,
    descending: bool,
    limit: int = 5,
) -> list[BenchmarkResultPoint]:
    try:
        ordered = sorted(
            result_set.results,
            key=lambda item: getattr(item, metric),
            reverse=descending,
        )
    except AttributeError as error:
        raise ValueError(f"Unknown metric '{metric}'.") from error
    return ordered[:limit]
