from llm_inference_characterization_bench.analysis import compare_scenario, summarize_by_runtime
from llm_inference_characterization_bench.config import SweepConfig
from llm_inference_characterization_bench.runner import BenchmarkRunner


def _result_set():
    config = SweepConfig(
        runtimes=["onnx_runtime", "onnx_dynamic_batching", "tensorrt_dynamic"],
        batch_sizes=[1, 8],
        input_lengths=[128],
        concurrencies=[4],
        requests_per_point=24,
        seed=5,
    )
    return BenchmarkRunner(config=config).run()


def test_summarize_by_runtime_returns_one_summary_per_runtime() -> None:
    summaries = summarize_by_runtime(_result_set())

    assert len(summaries) == 3
    assert {summary.runtime for summary in summaries} == {
        "onnx_runtime",
        "onnx_dynamic_batching",
        "tensorrt_dynamic",
    }


def test_compare_scenario_returns_expected_winner_keys() -> None:
    comparison = compare_scenario(
        _result_set(),
        batch_size=8,
        input_length=128,
        concurrency=4,
    )

    assert set(comparison.winners) == {"throughput", "p95_latency", "peak_memory"}
