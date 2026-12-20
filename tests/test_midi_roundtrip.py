from __future__ import annotations

from pathlib import Path

import pytest

from worker.config import load_classes
from worker.midi.exporter import MidiNote, export_midi, notes_from_classification, read_midi
from worker.ml.separator import classify_hit


def test_midi_roundtrip_preserves_explicit_notes(tmp_path: Path) -> None:
    notes = [
        MidiNote(tick=0, note=36, velocity=110, channel=0, duration_ticks=120),
        MidiNote(tick=240, note=38, velocity=90, channel=0, duration_ticks=60),
        MidiNote(tick=250, note=42, velocity=70, channel=1, duration_ticks=40),
    ]
    path = export_midi(notes, tmp_path / "midi" / "take.mid")
    loaded = read_midi(path)
    assert loaded == notes


def test_low_confidence_classification_emits_no_midi() -> None:
    result = classify_hit()
    classes = load_classes()
    assert result.confidence < classes["confidence_threshold"]
    assert result.fallback_mode == "dry_passthrough_plus_envelope"
    assert result.emit_midi is False
    assert notes_from_classification(result) == []


def test_export_refuses_to_overwrite_raw_dry(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="raw_dry.wav"):
        export_midi([], tmp_path / "raw_dry.wav")
