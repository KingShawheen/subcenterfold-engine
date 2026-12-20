from __future__ import annotations

import json
from pathlib import Path

from benchmarks.run_shootout_eval import main, run_eval, write_reports


def test_shootout_eval_scores_synthetic_fixtures(tmp_path: Path, repo_root: Path) -> None:
    payload = run_eval(repo_root, tmp_path / "work")
    assert payload["dubler_comparison_run"] is False
    assert payload["dubler_comparison_claimed"] is False
    assert payload["host_live_session_run"] is False
    assert payload["m4l_host_binaries_built"] is False
    assert payload["cli_audit_exit"] == 0
    assert payload["cli_process_exit"] == 0
    assert payload["max_score"] == 100
    assert len(payload["deliverables"]) == 5
    assert payload["total_score"] == sum(item["score"] for item in payload["deliverables"])
    names = [item["name"] for item in payload["deliverables"]]
    assert names == [
        "Working repository skeleton",
        "Max for Live bridge prototype",
        "Custom classifier & confidence gating",
        "Parallel sub/kick phase-alignment & mix audit tool",
        "Trade-off & failure-mode log",
    ]
    log = " ".join(payload["failure_mode_log"]).lower()
    assert "dubler" in log
    assert "not run" in log or "was not" in log or "no dubler" in log
    assert payload["deliverables"][0]["score"] >= 16
    assert payload["deliverables"][2]["score"] >= 16
    assert payload["deliverables"][3]["score"] >= 16


def test_shootout_cli_writes_report_without_dubler_claim(tmp_path: Path) -> None:
    out = tmp_path / "shootout_eval.json"
    code = main(["--out", str(out)])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    markdown = out.with_suffix(".md").read_text(encoding="utf-8")
    assert payload["dubler_comparison_claimed"] is False
    assert "Dubler was not run" in markdown
    assert "claimed a Dubler" not in markdown.lower()
    json_path, md_path = write_reports(payload, tmp_path / "again.json")
    assert json_path.is_file()
    assert md_path.is_file()
