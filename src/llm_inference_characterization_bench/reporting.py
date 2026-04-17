"""Reporting utilities for benchmark output."""

from __future__ import annotations

from .analysis import RuntimeSummary, compare_scenario, rank_points, summarize_by_runtime
from .results import BenchmarkResultPoint, BenchmarkResultSet


def render_text_report(result_set: BenchmarkResultSet) -> str:
    summaries = summarize_by_runtime(result_set)
    hottest = rank_points(
        result_set,
        metric="throughput_rps",
        descending=True,
        limit=5,
    )

    lines = [
        "LLM Inference Characterization Report",
        "=" * 37,
        "",
        "Runtime Summary",
        "-" * 15,
    ]
    lines.extend(_runtime_summary_lines(summaries))
    lines.extend(
        [
            "",
            "Top Throughput Scenarios",
            "-" * 24,
        ]
    )
    lines.extend(_result_lines(hottest))
    return "\n".join(lines)


def render_markdown_report(result_set: BenchmarkResultSet) -> str:
    summaries = summarize_by_runtime(result_set)
    top_throughput = rank_points(result_set, metric="throughput_rps", descending=True, limit=5)
    top_latency = rank_points(result_set, metric="p95_latency_ms", descending=False, limit=5)
    baseline = _pick_reference_scenario(result_set)
    scenario = compare_scenario(
        result_set,
        batch_size=baseline.batch_size,
        input_length=baseline.input_length,
        concurrency=baseline.concurrency,
    )

    lines = [
        "# LLM Inference Characterization Report",
        "",
        "## Runtime Summary",
        "",
        "| Runtime | Backend | Mode | Best Throughput (rps) | Best p95 (ms) | Lowest Peak Memory (MB) |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary.runtime} | {summary.backend} | {summary.serving_mode} | "
            f"{summary.best_throughput_rps:.3f} | {summary.best_p95_latency_ms:.3f} | "
            f"{summary.best_peak_memory_mb:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Baseline Comparison",
            "",
            (
                f"Reference scenario: batch size `{scenario.batch_size}`, input length `{scenario.input_length}`, "
                f"concurrency `{scenario.concurrency}`."
            ),
            "",
            f"- Best throughput: `{scenario.winners['throughput']}`",
            f"- Best p95 latency: `{scenario.winners['p95_latency']}`",
            f"- Lowest peak memory: `{scenario.winners['peak_memory']}`",
            "",
            "## Top Throughput Scenarios",
            "",
        ]
    )
    lines.extend(_markdown_result_lines(top_throughput))
    lines.extend(
        [
            "",
            "## Lowest p95 Latency Scenarios",
            "",
        ]
    )
    lines.extend(_markdown_result_lines(top_latency))
    return "\n".join(lines)


def _runtime_summary_lines(summaries: list[RuntimeSummary]) -> list[str]:
    lines: list[str] = []
    for summary in summaries:
        lines.append(
            f"{summary.runtime} ({summary.backend}, {summary.serving_mode}): "
            f"best throughput {summary.best_throughput_rps:.3f} rps, "
            f"best p95 {summary.best_p95_latency_ms:.3f} ms, "
            f"lowest peak memory {summary.best_peak_memory_mb:.3f} MB"
        )
    return lines


def _result_lines(points: list[BenchmarkResultPoint]) -> list[str]:
    return [
        (
            f"{point.runtime}: throughput {point.throughput_rps:.3f} rps, "
            f"p95 {point.p95_latency_ms:.3f} ms, "
            f"peak memory {point.peak_memory_mb:.3f} MB "
            f"(batch={point.batch_size}, input={point.input_length}, concurrency={point.concurrency})"
        )
        for point in points
    ]


def _markdown_result_lines(points: list[BenchmarkResultPoint]) -> list[str]:
    return [
        (
            f"- `{point.runtime}` at batch `{point.batch_size}`, input `{point.input_length}`, "
            f"concurrency `{point.concurrency}`: throughput `{point.throughput_rps:.3f}` rps, "
            f"p95 `{point.p95_latency_ms:.3f}` ms, peak memory `{point.peak_memory_mb:.3f}` MB"
        )
        for point in points
    ]


def _pick_reference_scenario(result_set: BenchmarkResultSet) -> BenchmarkResultPoint:
    ordered = sorted(
        result_set.results,
        key=lambda point: (point.batch_size, point.input_length, point.concurrency, point.runtime),
    )
    return ordered[0]
