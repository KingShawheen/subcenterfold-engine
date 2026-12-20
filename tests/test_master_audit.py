from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.synth import SR, decaying_tone, mixed_take, place, silence, write_wav
from worker.capture.watch_folder import ingest_wav
from worker.cli import main
from worker.dsp.master_audit import (
    audit_session,
    crest_factor_db,
    detect_plosives,
    integrated_lufs,
    measure_mix,
    stereo_correlation,
    true_peak_dbtp,
)
from worker.paths import RAW_DRY_NAME
from worker.process import process_session


def _sine(peak: float, freq_hz: float = 1000.0, duration_sec: float = 1.0) -> np.ndarray:
    t = np.arange(int(duration_sec * SR), dtype=np.float64) / SR
    return peak * np.sin(2.0 * np.pi * freq_hz * t)


def test_sine_crest_factor_is_about_3db() -> None:
    crest = crest_factor_db(_sine(0.5))
    assert crest == pytest.approx(3.0103, abs=0.05)


def test_true_peak_tracks_sine_amplitude() -> None:
    peak_dbtp = true_peak_dbtp(_sine(0.1))
    assert peak_dbtp == pytest.approx(-20.0, abs=0.15)


def test_mono_lufs_of_minus_20_dbfs_1khz_sine() -> None:
    lufs = integrated_lufs(_sine(0.1), SR)
    quieter = integrated_lufs(_sine(0.05), SR)
    stereo = integrated_lufs(np.column_stack([_sine(0.1), _sine(0.1)]), SR)
    # Single-channel BS.1770 of a -20 dBFS 1 kHz sine sits near -23 LUFS
    # after K-weighting. Dual-mono stereo is about 3 LU louder.
    assert lufs == pytest.approx(-23.0, abs=0.5)
    assert quieter == pytest.approx(lufs - 6.0, abs=0.15)
    assert stereo == pytest.approx(lufs + 3.0, abs=0.15)


def test_stereo_correlation_identical_and_inverted() -> None:
    left = _sine(0.2, duration_sec=0.25)
    same, applicable = stereo_correlation(np.column_stack([left, left]))
    inverted, _ = stereo_correlation(np.column_stack([left, -left]))
    mono, mono_applicable = stereo_correlation(left)
    assert applicable is True
    assert same == pytest.approx(1.0, abs=1e-6)
    assert inverted == pytest.approx(-1.0, abs=1e-6)
    assert mono_applicable is False
    assert mono == pytest.approx(1.0)


def test_plosive_detector_flags_low_band_burst() -> None:
    audio = silence(0.6)
    place(audio, decaying_tone(40.0, 0.08, peak=0.45), 0.2)
    events = detect_plosives(audio, SR, 20.0, 80.0)
    assert events
    assert abs(events[0].time_sec - 0.2) < 0.05
    assert events[0].band_ratio <= 1.5
    assert events[0].duration_sec < 0.25


def test_plosive_detector_ignores_high_hat() -> None:
    audio = silence(0.4)
    t = np.arange(int(0.05 * SR), dtype=np.float64) / SR
    hat = 0.3 * np.sin(2.0 * np.pi * 8000.0 * t) * np.exp(-t * 50.0)
    place(audio, hat, 0.15)
    events = detect_plosives(audio, SR, 20.0, 80.0)
    assert events == ()


def test_audit_session_writes_reports_and_keeps_raw_dry(tmp_path: Path) -> None:
    audio, _times = mixed_take()
    source = write_wav(tmp_path / "drop" / "take.wav", audio)
    session_dir = tmp_path / "session"
    ingest_wav(source, session_dir=session_dir, session_id="take")
    process_session(session_dir)
    raw_dry = session_dir / RAW_DRY_NAME
    before = raw_dry.read_bytes()

    result = audit_session(session_dir)
    assert raw_dry.read_bytes() == before
    mix_path = session_dir / "reports" / "mix_audit.json"
    plosive_path = session_dir / "reports" / "plosive_report.json"
    mix = json.loads(mix_path.read_text(encoding="utf-8"))
    plosives = json.loads(plosive_path.read_text(encoding="utf-8"))
    text = mix_path.read_text(encoding="utf-8") + plosive_path.read_text(encoding="utf-8")
    assert mix["source_wav"] == "mixes/dry_passthrough.wav"
    assert "integrated_lufs" in mix
    assert "true_peak_dbtp" in mix
    assert "crest_factor_db" in mix
    assert "stereo_correlation" in mix
    assert mix["raw_dry_mutated"] is False
    assert plosives["band_hz"] == [20.0, 80.0]
    assert str(tmp_path) not in text
    assert str(session_dir.resolve()) not in text
    assert result["mix_audit"] == "reports/mix_audit.json"


def test_audit_cli_works_without_process(tmp_path: Path) -> None:
    audio, _times = mixed_take()
    source = write_wav(tmp_path / "drop" / "take.wav", audio)
    session_dir = tmp_path / "session"
    ingest_wav(source, session_dir=session_dir, session_id="take")
    raw_dry = session_dir / RAW_DRY_NAME
    before = raw_dry.read_bytes()
    code = main(["audit", str(session_dir)])
    assert code == 0
    assert raw_dry.read_bytes() == before
    assert (session_dir / "reports" / "mix_audit.json").is_file()
    assert (session_dir / "reports" / "plosive_report.json").is_file()
    assert (session_dir / "reports" / "mix_targets.patch.json").is_file()
    mix = json.loads((session_dir / "reports" / "mix_audit.json").read_text(encoding="utf-8"))
    assert mix["source_wav"] == RAW_DRY_NAME


def test_measure_mix_reports_expected_fields() -> None:
    audit = measure_mix(_sine(0.2), SR, "tone.wav")
    assert audit.channels == 1
    assert audit.sample_rate_hz == SR
    assert audit.stereo_correlation_applicable is False
