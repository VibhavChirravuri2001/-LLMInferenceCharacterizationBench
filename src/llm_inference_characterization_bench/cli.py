"""Command-line interface for the benchmark harness."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import compare_scenario
from .config import SweepConfig
from .profiles import list_profiles
from .reporting import render_markdown_report, render_text_report
from .results import BenchmarkResultSet
from .runner import BenchmarkRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-bench",
        description="Benchmark and analyze LLM inference serving behavior.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    profiles_parser = subparsers.add_parser("profiles", help="List built-in runtime profiles.")
    profiles_parser.set_defaults(handler=_handle_profiles)

    run_parser = subparsers.add_parser("run", help="Run a benchmark sweep from a JSON config.")
    run_parser.add_argument("--config", required=True, help="Path to a sweep config JSON file.")
    run_parser.add_argument("--output", required=True, help="Path to write raw JSON results.")
    run_parser.add_argument(
        "--report",
        help="Optional path to write a Markdown summary report.",
    )
    run_parser.set_defaults(handler=_handle_run)

    report_parser = subparsers.add_parser("report", help="Render a report from existing results.")
    report_parser.add_argument("--results", required=True, help="Path to a benchmark results JSON file.")
    report_parser.add_argument(
        "--format",
        choices=("text", "markdown"),
        default="text",
        help="Report output format.",
    )
    report_parser.set_defaults(handler=_handle_report)

    compare_parser = subparsers.add_parser("compare", help="Compare runtimes for one scenario.")
    compare_parser.add_argument("--results", required=True, help="Path to a benchmark results JSON file.")
    compare_parser.add_argument("--batch-size", type=int, required=True)
    compare_parser.add_argument("--input-length", type=int, required=True)
    compare_parser.add_argument("--concurrency", type=int, required=True)
    compare_parser.set_defaults(handler=_handle_compare)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.handler(args)


def _handle_profiles(_: argparse.Namespace) -> int:
    for profile in list_profiles():
        print(
            f"{profile.name}: backend={profile.backend}, mode={profile.serving_mode}, "
            f"base_latency_ms={profile.base_latency_ms}, per_token_ms={profile.per_token_ms}"
        )
    return 0


def _handle_run(args: argparse.Namespace) -> int:
    config = SweepConfig.from_json(args.config)
    result_set = BenchmarkRunner(config=config).run()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_set.write_json(output_path)
    print(f"Wrote benchmark results to {output_path}")

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_markdown_report(result_set), encoding="utf-8")
        print(f"Wrote benchmark report to {report_path}")

    return 0


def _handle_report(args: argparse.Namespace) -> int:
    result_set = BenchmarkResultSet.from_json(args.results)
    if args.format == "markdown":
        print(render_markdown_report(result_set))
    else:
        print(render_text_report(result_set))
    return 0


def _handle_compare(args: argparse.Namespace) -> int:
    result_set = BenchmarkResultSet.from_json(args.results)
    scenario = compare_scenario(
        result_set,
        batch_size=args.batch_size,
        input_length=args.input_length,
        concurrency=args.concurrency,
    )
    print(
        f"Scenario batch={scenario.batch_size}, input={scenario.input_length}, "
        f"concurrency={scenario.concurrency}"
    )
    print(f"Best throughput: {scenario.winners['throughput']}")
    print(f"Best p95 latency: {scenario.winners['p95_latency']}")
    print(f"Lowest peak memory: {scenario.winners['peak_memory']}")
    return 0
