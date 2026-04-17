# LLM Inference Characterization Bench

A benchmarking and analysis harness for studying inference-serving behavior rather than only raw model execution speed.

## Why this project exists

Inference performance work in production systems is shaped by serving behavior:

- Batch size changes both throughput and tail latency.
- Input length changes compute cost and memory pressure.
- Concurrency changes queueing behavior and saturation points.
- Runtime choices change efficiency curves and latency stability.

This repository is designed to sweep those conditions, capture latency and throughput metrics, and make runtime or serving strategy comparisons easier to reason about.

## What it measures

- Parameter sweeps over batch size, input length, and concurrency
- Runtime/backend profiles for apples-to-apples comparisons
- Latency analysis with p50, p95, and max measurements
- Throughput and memory trend reporting
- Comparison workflows such as:
  - PyTorch vs ONNX Runtime
  - ONNX Runtime vs TensorRT
  - Single-request serving vs dynamic batching

## Current implementation

The current repository includes:

1. Config-driven sweep definitions
2. Synthetic request generation for inference-like workloads
3. Built-in runtime profiles for:
   - `pytorch_eager`
   - `onnx_runtime`
   - `onnx_dynamic_batching`
   - `tensorrt_dynamic`
4. Structured JSON result export
5. Text and Markdown reporting
6. CLI commands for running sweeps, rendering reports, and comparing scenarios

The runner is intentionally simulation-first so the repository is reproducible on any machine while still surfacing realistic serving tradeoffs like batching gains, queue penalties, and memory growth.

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

## CLI usage

List built-in runtime profiles:

```bash
llm-bench profiles
```

Run a sweep and emit both raw results and a Markdown report:

```bash
llm-bench run --config examples/sample_sweep.json --output results/run.json --report results/report.md
```

Render a text report from an existing result file:

```bash
llm-bench report --results results/run.json --format text
```

Compare runtimes for one operating point:

```bash
llm-bench compare --results results/run.json --batch-size 8 --input-length 512 --concurrency 8
```

## Example comparison story

One interview-friendly story this repo supports well is:

- Compare `onnx_runtime` vs `onnx_dynamic_batching`
- Sweep `batch_size` across `1, 4, 8, 16`
- Sweep `input_length` across `128, 512, 1024`
- Sweep `concurrency` across `1, 4, 8, 16`
- Show where dynamic batching improves throughput and where it hurts p95 due to batch formation delay

That aligns directly with inference workload characterization work rather than generic model benchmarking.

## Extension path

The synthetic profiles are meant to be a bridge, not a dead end. The same interfaces can later back:

- real ONNX Runtime session execution
- TensorRT-backed benchmarks
- Triton or custom inference server HTTP benchmarks
- GPU memory telemetry capture from live runs
