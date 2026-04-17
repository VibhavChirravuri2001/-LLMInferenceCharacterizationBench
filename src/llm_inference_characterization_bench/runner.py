"""Benchmark execution for synthetic inference-serving scenarios."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random
from statistics import median

from .config import BenchmarkMatrix, SweepConfig
from .profiles import RuntimeProfile, get_profile
from .results import BenchmarkResultPoint, BenchmarkResultSet


@dataclass(slots=True)
class BenchmarkRunner:
    config: SweepConfig

    def run(self) -> BenchmarkResultSet:
        matrix = BenchmarkMatrix.from_config(self.config)
        results: list[BenchmarkResultPoint] = []

        for runtime_name in matrix.runtimes:
            profile = get_profile(runtime_name)
            for batch_size in matrix.batch_sizes:
                for input_length in matrix.input_lengths:
                    for concurrency in matrix.concurrencies:
                        results.append(
                            self._run_point(
                                profile=profile,
                                batch_size=batch_size,
                                input_length=input_length,
                                concurrency=concurrency,
                            )
                        )

        return BenchmarkResultSet(results=results)

    def _run_point(
        self,
        *,
        profile: RuntimeProfile,
        batch_size: int,
        input_length: int,
        concurrency: int,
    ) -> BenchmarkResultPoint:
        seed_material = (
            f"{self.config.seed}:{profile.name}:{batch_size}:{input_length}:{concurrency}"
        ).encode("utf-8")
        rng_seed = int(hashlib.sha256(seed_material).hexdigest()[:8], 16)
        rng = random.Random(rng_seed)

        effective_batch_size = profile.effective_batch_size(batch_size, concurrency)
        cycle_latency_ms = _cycle_latency_ms(
            profile=profile,
            effective_batch_size=effective_batch_size,
            input_length=input_length,
            concurrency=concurrency,
        )
        latencies = _simulate_latencies(
            profile=profile,
            base_latency_ms=cycle_latency_ms,
            requests=self.config.requests_per_point,
            rng=rng,
        )

        cycles = math.ceil(self.config.requests_per_point / effective_batch_size)
        benchmark_window_ms = cycles * cycle_latency_ms
        throughput_rps = self.config.requests_per_point / (benchmark_window_ms / 1000.0)
        avg_memory_mb, peak_memory_mb = _memory_profile(
            profile=profile,
            input_length=input_length,
            concurrency=concurrency,
            effective_batch_size=effective_batch_size,
            rng=rng,
        )

        return BenchmarkResultPoint(
            runtime=profile.name,
            backend=profile.backend,
            serving_mode=profile.serving_mode,
            batch_size=batch_size,
            effective_batch_size=effective_batch_size,
            input_length=input_length,
            concurrency=concurrency,
            requests=self.config.requests_per_point,
            p50_latency_ms=round(_percentile(latencies, 0.50), 3),
            p95_latency_ms=round(_percentile(latencies, 0.95), 3),
            max_latency_ms=round(max(latencies), 3),
            throughput_rps=round(throughput_rps, 3),
            avg_memory_mb=round(avg_memory_mb, 3),
            peak_memory_mb=round(peak_memory_mb, 3),
        )


def _cycle_latency_ms(
    *,
    profile: RuntimeProfile,
    effective_batch_size: int,
    input_length: int,
    concurrency: int,
) -> float:
    batch_progress = (effective_batch_size - 1) / max(profile.max_efficient_batch_size - 1, 1)
    batch_efficiency = 1.0 - (profile.batch_gain * min(batch_progress, 1.0))
    compute_ms = (
        profile.base_latency_ms
        + (input_length * effective_batch_size * profile.per_token_ms * batch_efficiency)
        + (effective_batch_size * profile.per_request_overhead_ms)
    )

    queue_delay_ms = 0.0
    if concurrency > profile.concurrency_saturation:
        queue_delay_ms = (concurrency - profile.concurrency_saturation) * profile.queue_penalty_ms

    batching_delay_ms = profile.batching_window_ms if profile.serving_mode == "dynamic_batching" else 0.0
    return compute_ms + queue_delay_ms + batching_delay_ms


def _simulate_latencies(
    *,
    profile: RuntimeProfile,
    base_latency_ms: float,
    requests: int,
    rng: random.Random,
) -> list[float]:
    latencies: list[float] = []
    for _ in range(requests):
        jitter = rng.gauss(0.0, base_latency_ms * profile.jitter_scale)
        tail_penalty = 0.0
        if rng.random() < 0.08:
            tail_penalty = base_latency_ms * profile.tail_latency_scale * rng.uniform(0.35, 1.0)
        latencies.append(max(0.5, base_latency_ms + jitter + tail_penalty))
    return latencies


def _memory_profile(
    *,
    profile: RuntimeProfile,
    input_length: int,
    concurrency: int,
    effective_batch_size: int,
    rng: random.Random,
) -> tuple[float, float]:
    token_memory_mb = (input_length * effective_batch_size * profile.memory_per_token_kb) / 1024.0
    concurrency_memory_mb = concurrency * profile.memory_per_request_mb
    peak_memory_mb = profile.memory_base_mb + token_memory_mb + concurrency_memory_mb
    avg_memory_mb = peak_memory_mb * rng.uniform(0.88, 0.95)
    return avg_memory_mb, peak_memory_mb


def _percentile(values: list[float], percentile: float) -> float:
    if percentile == 0.50:
        return median(values)
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[rank]
