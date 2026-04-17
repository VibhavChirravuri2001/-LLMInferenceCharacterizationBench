from llm_inference_characterization_bench.config import SweepConfig
from llm_inference_characterization_bench.runner import BenchmarkRunner


def test_runner_generates_full_result_matrix() -> None:
    config = SweepConfig(
        runtimes=["onnx_runtime", "onnx_dynamic_batching"],
        batch_sizes=[1, 4],
        input_lengths=[128, 512],
        concurrencies=[1, 8],
        requests_per_point=32,
        seed=3,
    )

    result_set = BenchmarkRunner(config=config).run()

    assert len(result_set.results) == 16
    assert all(result.p50_latency_ms > 0 for result in result_set.results)
    assert all(result.p95_latency_ms >= result.p50_latency_ms for result in result_set.results)
    assert all(result.peak_memory_mb >= result.avg_memory_mb for result in result_set.results)


def test_single_request_profile_forces_effective_batch_to_one() -> None:
    config = SweepConfig(
        runtimes=["onnx_runtime"],
        batch_sizes=[8],
        input_lengths=[256],
        concurrencies=[16],
        requests_per_point=16,
    )

    result = BenchmarkRunner(config=config).run().results[0]

    assert result.batch_size == 8
    assert result.effective_batch_size == 1
