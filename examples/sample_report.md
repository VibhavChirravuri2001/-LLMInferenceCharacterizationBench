# LLM Inference Characterization Report

## Runtime Summary

| Runtime | Backend | Mode | Best Throughput (rps) | Best p95 (ms) | Lowest Peak Memory (MB) |
| --- | --- | --- | ---: | ---: | ---: |
| onnx_dynamic_batching | ONNX Runtime | dynamic_batching | 176.030 | 23.603 | 751.475 |
| onnx_runtime | ONNX Runtime | single_request | 51.083 | 20.722 | 714.875 |
| pytorch_eager | PyTorch | single_request | 37.258 | 29.044 | 839.125 |
| tensorrt_dynamic | TensorRT | dynamic_batching | 235.988 | 18.421 | 777.938 |

## Baseline Comparison

Reference scenario: batch size `1`, input length `128`, concurrency `1`.

- Best throughput: `tensorrt_dynamic`
- Best p95 latency: `tensorrt_dynamic`
- Lowest peak memory: `onnx_runtime`

## Top Throughput Scenarios

- `tensorrt_dynamic` at batch `16`, input `128`, concurrency `16`: throughput `235.988` rps, p95 `68.082` ms, peak memory `1047.000` MB
- `tensorrt_dynamic` at batch `8`, input `128`, concurrency `8`: throughput `178.912` rps, p95 `47.708` ms, peak memory `903.500` MB
- `tensorrt_dynamic` at batch `8`, input `128`, concurrency `16`: throughput `178.912` rps, p95 `47.091` ms, peak memory `1039.500` MB
- `tensorrt_dynamic` at batch `16`, input `128`, concurrency `8`: throughput `178.912` rps, p95 `47.000` ms, peak memory `903.500` MB
- `onnx_dynamic_batching` at batch `16`, input `128`, concurrency `16`: throughput `176.030` rps, p95 `91.384` ms, peak memory `998.600` MB

## Lowest p95 Latency Scenarios

- `tensorrt_dynamic` at batch `1`, input `128`, concurrency `16`: throughput `56.600` rps, p95 `18.421` ms, peak memory `1032.938` MB
- `tensorrt_dynamic` at batch `1`, input `128`, concurrency `1`: throughput `56.600` rps, p95 `18.592` ms, peak memory `777.938` MB
- `tensorrt_dynamic` at batch `1`, input `128`, concurrency `8`: throughput `56.600` rps, p95 `18.737` ms, peak memory `896.938` MB
- `tensorrt_dynamic` at batch `16`, input `128`, concurrency `1`: throughput `56.600` rps, p95 `18.752` ms, peak memory `777.938` MB
- `tensorrt_dynamic` at batch `4`, input `128`, concurrency `1`: throughput `56.600` rps, p95 `18.756` ms, peak memory `777.938` MB