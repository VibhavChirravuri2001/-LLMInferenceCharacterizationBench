# LLM Inference Characterization Bench

A benchmarking and analysis harness for studying inference-serving behavior rather than only raw model execution speed.

## Why this project exists

Inference performance work in production systems is shaped by serving behavior:

- Batch size changes both throughput and tail latency.
- Input length changes compute cost and memory pressure.
- Concurrency changes queueing behavior and saturation points.
- Runtime choices change efficiency curves and latency stability.

This repository is designed to sweep those conditions, capture latency and throughput metrics, and make runtime or serving strategy comparisons easier to reason about.

## Planned capabilities

- Parameter sweeps over batch size, input length, and concurrency
- Runtime/backend profiles for apples-to-apples comparisons
- Latency analysis with p50, p95, and max measurements
- Throughput and memory trend reporting
- Comparison workflows such as:
  - PyTorch vs ONNX Runtime
  - ONNX Runtime vs TensorRT
  - Single-request serving vs dynamic batching

## Initial scope

The first implementation focuses on a reproducible benchmark harness with:

1. Config-driven sweep definitions
2. Synthetic request generation for inference-like workloads
3. Pluggable backend profiles
4. Structured result export and summary reporting

This gives the repo a strong foundation for extending into real runtime-backed benchmarks later.

## Repository layout

```text
src/llm_inference_characterization_bench/
tests/
examples/
docs/
```

## Development

```bash
python -m pip install -e .[dev]
pytest
```
