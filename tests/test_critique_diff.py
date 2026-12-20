from __future__ import annotations

import json
from pathlib import Path

from tests.synth import mixed_take, write_wav
from worker.capture.watch_folder import ingest_wav
from worker.cli import main
from worker.config import CONFIG_DIR
from worker.loop.critique_diff import propose_mix_patch
from worker.paths import RAW_DRY_NAME


def test_critique_writes_unapplied_patch_and_leaves_targets(tmp_path: Path) -> None:
    audio, _times = mixed_take()
    source = write_wav(tmp_path / "drop" / "take.wav", audio)
    session_dir = tmp_path / "session"
    ingest_wav(source, session_dir=session_dir, session_id="take")
    raw_dry = session_dir / RAW_DRY_NAME
    raw_before = raw_dry.read_bytes()
    targets_path = CONFIG_DIR / "mix_targets.yaml"
    targets_before = targets_path.read_bytes()

    assert main(["audit", str(session_dir)]) == 0
    patch_path = session_dir / "reports" / "mix_targets.patch.json"
    patch = json.loads(patch_path.read_text(encoding="utf-8"))
    text = patch_path.read_text(encoding="utf-8")
    assert patch["schema"] == "mix_targets.patch.v1"
    assert patch["applied"] is False
    assert patch["mix_targets_yaml_mutated"] is False
    assert patch["raw_dry_mutated"] is False
    assert patch["source_targets"] == "configs/mix_targets.yaml"
    assert raw_dry.read_bytes() == raw_before
    assert targets_path.read_bytes() == targets_before
    assert str(tmp_path) not in text
    assert str(session_dir.resolve()) not in text


def test_propose_mix_patch_does_not_rewrite_mix_wav(tmp_path: Path) -> None:
    audio, _times = mixed_take()
    source = write_wav(tmp_path / "take.wav", audio)
    session_dir = tmp_path / "session"
    ingest_wav(source, session_dir=session_dir, session_id="take")
    assert main(["process", str(session_dir)]) == 0
    mix_path = session_dir / "mixes" / "dry_passthrough.wav"
    mix_before = mix_path.read_bytes()
    result = propose_mix_patch(session_dir)
    assert result["applied"] is False
    assert mix_path.read_bytes() == mix_before
