from __future__ import annotations

from pathlib import Path

import pytest

from worker.capture.watch_folder import ingest_wav, inspect_wav, watch_drop_folder
from worker.cli import main


def test_inspect_does_not_mutate_source_wav(sine_wav: Path) -> None:
    before = sine_wav.read_bytes()
    manifest = inspect_wav(sine_wav, session_id="take")
    assert sine_wav.read_bytes() == before
    assert manifest.raw_wav == "take.wav"
    assert "/" not in manifest.raw_wav
    assert "\\" not in manifest.raw_wav
    assert manifest.sample_rate_hz == 48000
    assert manifest.channels == 1
    assert manifest.clipped is False


def test_watch_folder_writes_reports_and_keeps_source(sine_wav: Path, tmp_path: Path) -> None:
    before = sine_wav.read_bytes()
    sessions_root = tmp_path / "sessions"
    written = watch_drop_folder(sine_wav.parent, sessions_root)
    assert sine_wav.read_bytes() == before
    assert written
    session_dir = sessions_root / "take"
    raw_dry = session_dir / "raw_dry.wav"
    assert raw_dry.exists()
    assert (session_dir / "stems").is_dir()
    assert (session_dir / "midi").is_dir()
    assert (session_dir / "mixes").is_dir()
    manifest_path = session_dir / "reports" / "session.json"
    assert manifest_path.is_file()
    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in manifest_text
    assert str(sine_wav.resolve()) not in manifest_text
    assert raw_dry.read_bytes() == before


def test_ingest_never_overwrites_existing_raw_dry(sine_wav: Path, tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    ingest_wav(sine_wav, session_dir=session_dir, session_id="take")
    raw_dry = session_dir / "raw_dry.wav"
    original = raw_dry.read_bytes()
    other = tmp_path / "other.wav"
    other.write_bytes(original + b"\x00\x00")
    with pytest.raises(FileExistsError, match="raw_dry.wav"):
        ingest_wav(other, session_dir=session_dir, session_id="take")
    assert raw_dry.read_bytes() == original
    assert sine_wav.read_bytes() == original


def test_record_prep_cli_writes_session_json(sine_wav: Path, tmp_path: Path) -> None:
    session_dir = tmp_path / "cli-session"
    code = main(
        [
            "record-prep",
            str(sine_wav),
            "--session-dir",
            str(session_dir),
            "--session-id",
            "cli-take",
        ]
    )
    assert code == 0
    assert (session_dir / "reports" / "session.json").is_file()
    assert sine_wav.exists()
