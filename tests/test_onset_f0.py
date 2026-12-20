from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.synth import SR, decaying_tone, glide_tone, place, silence, sustained_tone, write_wav
from worker.dsp.onset_f0 import detect_onsets, track_f0, track_onset_f0


def test_onset_times_keep_microtiming(tmp_path: Path) -> None:
    audio = silence(0.8)
    first = 0.117
    second = 0.413
    place(audio, decaying_tone(90.0, 0.08, peak=0.45), first)
    place(audio, decaying_tone(180.0, 0.06, peak=0.4), second)
    path = write_wav(tmp_path / "clicks.wav", audio)
    track = track_onset_f0(path)
    times = [onset.time_sec for onset in track.onsets]
    assert track.hard_quantize is False
    assert any(abs(time - first) < 0.03 for time in times)
    assert any(abs(time - second) < 0.03 for time in times)
    sixteenth = 0.125
    assert all(abs(time / sixteenth - round(time / sixteenth)) > 0.02 or abs(time - first) < 0.03 for time in times)


def test_f0_tracks_sub_hum_without_autotune(tmp_path: Path) -> None:
    audio = sustained_tone(80.0, 0.4, peak=0.3)
    path = write_wav(tmp_path / "hum.wav", audio)
    frames = track_f0(audio, SR)
    voiced = [frame.f0_hz for frame in frames if frame.voiced and frame.f0_hz is not None]
    assert voiced
    median = float(np.median(np.asarray(voiced)))
    assert abs(median - 80.0) < 3.0
    track = track_onset_f0(path)
    assert track.auto_tune is False


def test_f0_follows_glide() -> None:
    audio = glide_tone(196.0, 247.0, 0.35, peak=0.3)
    frames = [frame.f0_hz for frame in track_f0(audio, SR) if frame.voiced and frame.f0_hz]
    assert len(frames) >= 4
    assert frames[-1] > frames[0] + 15.0


def test_detect_onsets_on_empty_audio() -> None:
    assert detect_onsets(np.zeros(0), SR) == []
