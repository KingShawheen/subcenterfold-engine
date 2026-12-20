from __future__ import annotations

import json
from pathlib import Path

from tests.synth import mixed_take, write_wav
from worker.capture.watch_folder import ingest_wav
from worker.cli import main
from worker.midi.exporter import read_midi, read_midi_performance, seconds_to_ticks
from worker.paths import RAW_DRY_NAME


def test_process_cli_writes_derived_files_and_keeps_raw_dry(tmp_path: Path) -> None:
    audio, times = mixed_take()
    source = write_wav(tmp_path / "drop" / "take.wav", audio)
    session_dir = tmp_path / "session"
    ingest_wav(source, session_dir=session_dir, session_id="take")
    raw_dry = session_dir / RAW_DRY_NAME
    before = raw_dry.read_bytes()

    code = main(["process", str(session_dir)])
    assert code == 0
    assert raw_dry.read_bytes() == before
    assert (session_dir / "stems" / "percussive.wav").is_file()
    assert (session_dir / "stems" / "harmonic.wav").is_file()
    assert (session_dir / "midi" / "performance.mid").is_file()
    assert (session_dir / "mixes" / "dry_passthrough.wav").is_file()
    report_path = session_dir / "reports" / "process.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report_text = report_path.read_text(encoding="utf-8")
    assert report["raw_wav"] == RAW_DRY_NAME
    assert report["hard_quantize"] is False
    assert report["auto_tune"] is False
    assert str(tmp_path) not in report_text
    assert str(session_dir.resolve()) not in report_text

    notes = read_midi(session_dir / "midi" / "performance.mid")
    assert notes
    kick_tick = seconds_to_ticks(times["kick"])
    assert any(abs(note.tick - kick_tick) <= seconds_to_ticks(0.03) for note in notes)
    _notes, bends, ccs = read_midi_performance(session_dir / "midi" / "performance.mid")
    assert ccs
    assert any(note.velocity > 1 for note in notes)


def test_process_emits_pitch_bend_for_glide(tmp_path: Path) -> None:
    from tests.synth import SR, glide_tone, silence

    audio = silence(0.6)
    glide = glide_tone(220.0, 277.0, 0.35, peak=0.32)
    start = int(0.12 * SR)
    audio[start : start + glide.size] += glide
    source = write_wav(tmp_path / "glide.wav", audio)
    session_dir = tmp_path / "session"
    ingest_wav(source, session_dir=session_dir, session_id="glide")
    assert main(["process", str(session_dir)]) == 0
    _notes, bends, _ccs = read_midi_performance(session_dir / "midi" / "performance.mid")
    assert bends
    values = [bend.value for bend in bends]
    assert max(values) != min(values)
    assert 0 < min(values) < max(values) < 16383
