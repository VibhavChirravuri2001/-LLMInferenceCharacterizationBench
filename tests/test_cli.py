import json
from pathlib import Path

from llm_inference_characterization_bench.cli import main


def test_cli_run_writes_results_and_report(monkeypatch) -> None:
    workspace_tmp = Path(__file__).resolve().parents[1] / ".tmp_test_cli"
    workspace_tmp.mkdir(exist_ok=True)
    config_path = workspace_tmp / "config.json"
    output_path = workspace_tmp / "results.json"
    report_path = workspace_tmp / "report.md"

    config_path.write_text(
        json.dumps(
            {
                "runtimes": ["onnx_runtime", "onnx_dynamic_batching"],
                "batch_sizes": [1, 4],
                "input_lengths": [128],
                "concurrencies": [1, 4],
                "requests_per_point": 20,
                "seed": 9,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "llm-bench",
            "run",
            "--config",
            str(config_path),
            "--output",
            str(output_path),
            "--report",
            str(report_path),
        ],
    )

    exit_code = main()

    assert exit_code == 0
    assert output_path.exists()
    assert report_path.exists()
    assert "\"results\"" in output_path.read_text(encoding="utf-8")
    assert "# LLM Inference Characterization Report" in report_path.read_text(encoding="utf-8")
