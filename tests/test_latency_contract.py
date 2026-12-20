from __future__ import annotations

from pathlib import Path

from worker.cli import main
from worker.config import load_classes, load_mix_targets, load_rig
from worker.live_contract import (
    FORBIDDEN_CALLBACK_IMPORTS,
    OSC_ADDRESSES,
    live_callback_uses_ai,
    max_live_callback_latency_ms,
)


def test_live_callback_latency_budget_is_10_ms() -> None:
    rig = load_rig()
    assert rig["max_live_callback_latency_ms"] == 10.0
    assert max_live_callback_latency_ms() == 10.0


def test_zero_ai_in_live_callback() -> None:
    assert live_callback_uses_ai() is False


def test_pocket_preserving_defaults() -> None:
    targets = load_mix_targets()
    classes = load_classes()
    assert targets["hard_quantize_default"] is False
    assert targets["auto_tune_default"] is False
    assert classes["fallback_mode"] == "dry_passthrough_plus_envelope"
    assert classes["confidence_threshold"] == 0.65


def test_m4l_live_sources_have_no_ai_imports(repo_root: Path) -> None:
    sources = [
        repo_root / "m4l" / "src" / "osc_midi_router.js",
        repo_root / "m4l" / "src" / "transient_gate.gendsp",
    ]
    for path in sources:
        text = path.read_text(encoding="utf-8").lower()
        for banned in FORBIDDEN_CALLBACK_IMPORTS:
            assert banned not in text
        for address in OSC_ADDRESSES:
            if path.suffix == ".js":
                assert address in path.read_text(encoding="utf-8")


def test_cli_entrypoint_imports() -> None:
    from worker.cli import main as cli_main

    assert callable(cli_main)
    assert callable(main)
