"""Post-take process lane: onset/F0, separation, gated MIDI, derived files.

Reads immutable raw_dry.wav and writes only under stems/, midi/, mixes/,
and reports/. Reports store filenames, never absolute capture paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from worker.dsp.onset_f0 import load_mono, track_onset_f0
from worker.midi.exporter import export_multilane_midi, lanes_from_classifications
from worker.ml.separator import classify_take, separate_harmonic_percussive, write_stems
from worker.paths import RAW_DRY_NAME, assert_not_raw_dry, ensure_derived_dirs, session_layout


def _event_payload(event) -> dict[str, object]:
    return {
        "label": event.label,
        "confidence": event.confidence,
        "fallback_mode": event.fallback_mode,
        "emit_midi": event.emit_midi,
        "time_sec": event.time_sec,
        "duration_sec": event.duration_sec,
        "peak": event.peak,
        "f0_hz": event.f0_hz,
        "lane": event.lane,
    }


def process_session(session_dir: Path) -> dict[str, str]:
    session_dir = Path(session_dir)
    layout = ensure_derived_dirs(session_dir)
    raw_dry = layout["raw_dry"]
    if not raw_dry.is_file():
        raise FileNotFoundError(f"missing {RAW_DRY_NAME}")
    before = raw_dry.read_bytes()

    samples, sample_rate_hz = load_mono(raw_dry)
    track = track_onset_f0(raw_dry, samples=samples, sample_rate_hz=sample_rate_hz)
    separation = separate_harmonic_percussive(samples, sample_rate_hz)
    classified = classify_take(
        samples,
        sample_rate_hz,
        separation=separation,
        f0_frames=list(track.f0_frames),
    )
    write_stems(separation, layout["stems"])

    midi_path = layout["midi"] / "performance.mid"
    assert_not_raw_dry(midi_path)
    lanes = lanes_from_classifications(classified.events, f0_frames=track.f0_frames)
    export_multilane_midi(lanes, midi_path)

    mix_path = layout["mixes"] / "dry_passthrough.wav"
    assert_not_raw_dry(mix_path)
    sf.write(mix_path, np.asarray(samples, dtype=np.float32), sample_rate_hz, subtype="PCM_24")

    report = {
        "raw_wav": RAW_DRY_NAME,
        "sample_rate_hz": sample_rate_hz,
        "hard_quantize": False,
        "auto_tune": False,
        "onset_count": len(track.onsets),
        "onsets": [
            {
                "time_sec": onset.time_sec,
                "sample_index": onset.sample_index,
                "strength": onset.strength,
                "peak": onset.peak,
            }
            for onset in track.onsets
        ],
        "voiced_f0_hz": [
            frame.f0_hz for frame in track.f0_frames if frame.voiced and frame.f0_hz is not None
        ][:32],
        "events": [_event_payload(event) for event in classified.events],
        "dry_passthrough_count": len(classified.dry_passthrough),
        "midi_event_count": len(classified.midi_events),
        "outputs": {
            "stems": ["percussive.wav", "harmonic.wav", "residual.wav"],
            "midi": "performance.mid",
            "mixes": "dry_passthrough.wav",
        },
    }
    report_path = layout["reports"] / "process.json"
    report_text = json.dumps(report, indent=2)
    if str(session_dir.resolve()) in report_text or str(raw_dry.resolve()) in report_text:
        raise RuntimeError("process report must not store absolute paths")
    report_path.write_text(report_text, encoding="utf-8")

    if raw_dry.read_bytes() != before:
        raise RuntimeError("process mutated immutable raw_dry.wav")
    return {
        "raw_wav": RAW_DRY_NAME,
        "midi": "midi/performance.mid",
        "report": "reports/process.json",
        "mix": "mixes/dry_passthrough.wav",
    }


def session_raw_dry(session_dir: Path) -> Path:
    return session_layout(session_dir)["raw_dry"]
