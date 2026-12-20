from __future__ import annotations

from pathlib import Path

import pytest

from worker.config import load_classes
from worker.midi.exporter import (
    MidiBend,
    MidiCC,
    MidiLane,
    MidiNote,
    export_midi,
    export_multilane_midi,
    notes_from_classification,
    read_midi,
    read_midi_performance,
    seconds_to_ticks,
)
from worker.ml.separator import Classification, classify_hit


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


def test_seconds_to_ticks_does_not_snap_to_sixteenth() -> None:
    tick = seconds_to_ticks(0.213)
    sixteenth = seconds_to_ticks(0.125)
    assert tick != sixteenth
    assert tick == seconds_to_ticks(0.213)


def test_multilane_roundtrip_keeps_velocity_bend_and_cc(tmp_path: Path) -> None:
    lanes = [
        MidiLane(
            name="drums",
            notes=[MidiNote(tick=17, note=36, velocity=111, channel=9, duration_ticks=40)],
            ccs=[MidiCC(tick=17, control=11, value=111, channel=9)],
        ),
        MidiLane(
            name="melodic",
            notes=[MidiNote(tick=33, note=45, velocity=80, channel=0, duration_ticks=90)],
            bends=[MidiBend(tick=33, value=9000, channel=0), MidiBend(tick=50, value=9800, channel=0)],
        ),
    ]
    path = export_multilane_midi(lanes, tmp_path / "midi" / "lanes.mid")
    notes, bends, ccs = read_midi_performance(path)
    assert MidiNote(tick=17, note=36, velocity=111, channel=9, duration_ticks=40) in notes
    assert MidiNote(tick=33, note=45, velocity=80, channel=0, duration_ticks=90) in notes
    assert bends[0].value == 9000
    assert bends[1].value == 9800
    assert ccs[0].value == 111


def test_high_confidence_classification_emits_unquantized_note() -> None:
    result = Classification(
        label="kick",
        confidence=0.9,
        fallback_mode="dry_passthrough_plus_envelope",
        emit_midi=True,
        time_sec=0.213,
        duration_sec=0.08,
        peak=0.4,
    )
    notes = notes_from_classification(result)
    assert len(notes) == 1
    assert notes[0].tick == seconds_to_ticks(0.213)
    assert notes[0].velocity == 51
    assert notes[0].note == 36
