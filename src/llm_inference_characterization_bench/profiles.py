"""Runtime and serving profiles used by the benchmark runner."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RuntimeProfile:
    """Synthetic backend profile that approximates serving behavior."""

    name: str
    backend: str
    serving_mode: str
    base_latency_ms: float
    per_token_ms: float
    per_request_overhead_ms: float
    max_efficient_batch_size: int
    batch_gain: float
    concurrency_saturation: int
    queue_penalty_ms: float
    memory_base_mb: float
    memory_per_request_mb: float
    memory_per_token_kb: float
    batching_window_ms: float = 0.0
    jitter_scale: float = 0.04
    tail_latency_scale: float = 0.10

    def effective_batch_size(self, target_batch_size: int, concurrency: int) -> int:
        if self.serving_mode == "single_request":
            return 1
        return max(1, min(target_batch_size, concurrency))


DEFAULT_PROFILES: dict[str, RuntimeProfile] = {
    "pytorch_eager": RuntimeProfile(
        name="pytorch_eager",
        backend="PyTorch",
        serving_mode="single_request",
        base_latency_ms=18.0,
        per_token_ms=0.055,
        per_request_overhead_ms=1.8,
        max_efficient_batch_size=2,
        batch_gain=0.03,
        concurrency_saturation=5,
        queue_penalty_ms=1.8,
        memory_base_mb=820.0,
        memory_per_request_mb=18.0,
        memory_per_token_kb=9.0,
        batching_window_ms=0.0,
        jitter_scale=0.05,
        tail_latency_scale=0.13,
    ),
    "onnx_runtime": RuntimeProfile(
        name="onnx_runtime",
        backend="ONNX Runtime",
        serving_mode="single_request",
        base_latency_ms=13.0,
        per_token_ms=0.042,
        per_request_overhead_ms=1.2,
        max_efficient_batch_size=2,
        batch_gain=0.04,
        concurrency_saturation=7,
        queue_penalty_ms=1.2,
        memory_base_mb=700.0,
        memory_per_request_mb=14.0,
        memory_per_token_kb=7.0,
        batching_window_ms=0.0,
        jitter_scale=0.04,
        tail_latency_scale=0.11,
    ),
    "onnx_dynamic_batching": RuntimeProfile(
        name="onnx_dynamic_batching",
        backend="ONNX Runtime",
        serving_mode="dynamic_batching",
        base_latency_ms=14.5,
        per_token_ms=0.039,
        per_request_overhead_ms=0.8,
        max_efficient_batch_size=12,
        batch_gain=0.32,
        concurrency_saturation=14,
        queue_penalty_ms=0.8,
        memory_base_mb=735.0,
        memory_per_request_mb=15.5,
        memory_per_token_kb=7.8,
        batching_window_ms=2.0,
        jitter_scale=0.035,
        tail_latency_scale=0.09,
    ),
    "tensorrt_dynamic": RuntimeProfile(
        name="tensorrt_dynamic",
        backend="TensorRT",
        serving_mode="dynamic_batching",
        base_latency_ms=11.5,
        per_token_ms=0.031,
        per_request_overhead_ms=0.7,
        max_efficient_batch_size=16,
        batch_gain=0.38,
        concurrency_saturation=18,
        queue_penalty_ms=0.6,
        memory_base_mb=760.0,
        memory_per_request_mb=17.0,
        memory_per_token_kb=7.5,
        batching_window_ms=1.5,
        jitter_scale=0.03,
        tail_latency_scale=0.08,
    ),
}


def get_profile(name: str) -> RuntimeProfile:
    try:
        return DEFAULT_PROFILES[name]
    except KeyError as error:
        available = ", ".join(sorted(DEFAULT_PROFILES))
        raise KeyError(f"Unknown runtime profile '{name}'. Available: {available}") from error


def list_profiles() -> list[RuntimeProfile]:
    return [DEFAULT_PROFILES[name] for name in sorted(DEFAULT_PROFILES)]
