"""Standard MIDI File codec and multi-lane beatbox export.

Writes already-decided note, pitch-bend, and CC events. Low-confidence
classifications emit no MIDI. Timing stays in seconds-to-ticks conversion
with no hard quantization, and pitch bend carries unsnapped F0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from worker.config import load_classes, load_mix_targets
from worker.dsp.onset_f0 import F0Frame, hz_to_midi
from worker.ml.separator import Classification
from worker.paths import assert_not_raw_dry


DEFAULT_TEMPO_BPM = 120.0
DEFAULT_PPQ = 480
PITCH_BEND_RANGE_SEMITONES = 12.0
DRUM_CHANNEL = 9
MELODIC_CHANNEL = 0

DRUM_NOTES = {
    "kick": 36,
    "snare": 38,
    "inward_k": 40,
    "hat_closed": 42,
    "hat_open": 46,
    "lip_roll": 39,
    "click": 37,
}


@dataclass(frozen=True)
class MidiNote:
    tick: int
    note: int
    velocity: int
    channel: int = 0
    duration_ticks: int = 120


@dataclass(frozen=True)
class MidiBend:
    tick: int
    value: int
    channel: int = 0


@dataclass(frozen=True)
class MidiCC:
    tick: int
    control: int
    value: int
    channel: int = 0


@dataclass
class MidiLane:
    name: str
    notes: list[MidiNote] = field(default_factory=list)
    bends: list[MidiBend] = field(default_factory=list)
    ccs: list[MidiCC] = field(default_factory=list)


def seconds_to_ticks(
    time_sec: float,
    tempo_bpm: float = DEFAULT_TEMPO_BPM,
    ticks_per_quarter: int = DEFAULT_PPQ,
) -> int:
    """Convert seconds to ticks without snapping to a beat grid."""
    targets = load_mix_targets()
    if bool(targets.get("hard_quantize_default", False)):
        raise RuntimeError("hard quantization default must stay off")
    ticks = time_sec * (float(tempo_bpm) / 60.0) * int(ticks_per_quarter)
    return max(0, int(round(ticks)))


def velocity_from_peak(peak: float) -> int:
    return int(np.clip(round(float(peak) * 127.0), 1, 127))


def midi_note_from_f0(f0_hz: float) -> tuple[int, float]:
    """Nearest MIDI note plus residual cents. Audio pitch is not snapped."""
    midi_float = float(hz_to_midi(f0_hz))
    note = int(np.clip(round(midi_float), 0, 127))
    cents = (midi_float - note) * 100.0
    return note, cents


def pitch_bend_from_cents(cents: float, range_semitones: float = PITCH_BEND_RANGE_SEMITONES) -> int:
    span = max(range_semitones, 1e-6) * 100.0
    value = 8192 + int(round((float(cents) / span) * 8191.0))
    return int(np.clip(value, 0, 16383))


def notes_from_classification(
    result: Classification,
    tempo_bpm: float = DEFAULT_TEMPO_BPM,
    ticks_per_quarter: int = DEFAULT_PPQ,
) -> list[MidiNote]:
    classes = load_classes()
    threshold = float(classes["confidence_threshold"])
    if result.confidence < threshold or not result.emit_midi or result.label is None:
        return []
    tick = seconds_to_ticks(result.time_sec, tempo_bpm=tempo_bpm, ticks_per_quarter=ticks_per_quarter)
    duration = max(
        1,
        seconds_to_ticks(
            max(result.duration_sec, 0.03),
            tempo_bpm=tempo_bpm,
            ticks_per_quarter=ticks_per_quarter,
        ),
    )
    velocity = velocity_from_peak(result.peak if result.peak > 0 else 0.6)
    if result.label in DRUM_NOTES:
        return [
            MidiNote(
                tick=tick,
                note=DRUM_NOTES[result.label],
                velocity=velocity,
                channel=DRUM_CHANNEL,
                duration_ticks=duration,
            )
        ]
    if result.f0_hz:
        note, _cents = midi_note_from_f0(result.f0_hz)
        return [
            MidiNote(
                tick=tick,
                note=note,
                velocity=velocity,
                channel=MELODIC_CHANNEL,
                duration_ticks=duration,
            )
        ]
    return []


def _vlq(value: int) -> bytes:
    buffer = [value & 0x7F]
    value >>= 7
    while value:
        buffer.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(buffer))


def _read_vlq(data: bytes, index: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[index]
        index += 1
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value, index


def _encode_track(events: list[tuple[int, bytes]]) -> bytes:
    events = sorted(events, key=lambda item: item[0])
    track = bytearray()
    last_tick = 0
    for tick, payload in events:
        track.extend(_vlq(max(0, tick - last_tick)))
        track.extend(payload)
        last_tick = tick
    track.extend(_vlq(0))
    track.extend(b"\xff\x2f\x00")
    return b"MTrk" + len(track).to_bytes(4, "big") + bytes(track)


def _note_events(notes: list[MidiNote]) -> list[tuple[int, bytes]]:
    events: list[tuple[int, bytes]] = []
    for note in notes:
        status_on = 0x90 | (note.channel & 0x0F)
        status_off = 0x80 | (note.channel & 0x0F)
        events.append((note.tick, bytes([status_on, note.note & 0x7F, note.velocity & 0x7F])))
        events.append(
            (
                note.tick + note.duration_ticks,
                bytes([status_off, note.note & 0x7F, 0]),
            )
        )
    return events


def _bend_events(bends: list[MidiBend]) -> list[tuple[int, bytes]]:
    events: list[tuple[int, bytes]] = []
    for bend in bends:
        value = int(np.clip(bend.value, 0, 16383))
        lsb = value & 0x7F
        msb = (value >> 7) & 0x7F
        events.append((bend.tick, bytes([0xE0 | (bend.channel & 0x0F), lsb, msb])))
    return events


def _cc_events(ccs: list[MidiCC]) -> list[tuple[int, bytes]]:
    return [
        (cc.tick, bytes([0xB0 | (cc.channel & 0x0F), cc.control & 0x7F, cc.value & 0x7F]))
        for cc in ccs
    ]


def export_midi(notes: list[MidiNote], out_path: Path, ticks_per_quarter: int = DEFAULT_PPQ) -> Path:
    out_path = Path(out_path)
    assert_not_raw_dry(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big")
    header += (1).to_bytes(2, "big") + int(ticks_per_quarter).to_bytes(2, "big")
    out_path.write_bytes(header + _encode_track(_note_events(notes)))
    return out_path


def export_multilane_midi(
    lanes: list[MidiLane],
    out_path: Path,
    ticks_per_quarter: int = DEFAULT_PPQ,
    tempo_bpm: float = DEFAULT_TEMPO_BPM,
) -> Path:
    out_path = Path(out_path)
    assert_not_raw_dry(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tempo_us = int(round(60_000_000 / float(tempo_bpm)))
    meta_events = [
        (0, b"\xff\x51\x03" + tempo_us.to_bytes(3, "big")),
        (0, b"\xff\x03\x0aCenterfold"),
    ]
    chunks = [_encode_track(meta_events)]
    for lane in lanes:
        name = lane.name.encode("ascii", errors="replace")[:127]
        events: list[tuple[int, bytes]] = [(0, b"\xff\x03" + bytes([len(name)]) + name)]
        events.extend(_note_events(lane.notes))
        events.extend(_bend_events(lane.bends))
        events.extend(_cc_events(lane.ccs))
        chunks.append(_encode_track(events))

    header = b"MThd" + (6).to_bytes(4, "big") + (1).to_bytes(2, "big")
    header += len(chunks).to_bytes(2, "big") + int(ticks_per_quarter).to_bytes(2, "big")
    out_path.write_bytes(header + b"".join(chunks))
    return out_path


def _parse_track(track: bytes) -> tuple[list[MidiNote], list[MidiBend], list[MidiCC]]:
    notes: list[MidiNote] = []
    bends: list[MidiBend] = []
    ccs: list[MidiCC] = []
    pending: dict[tuple[int, int], tuple[int, int]] = {}
    tick = 0
    cursor = 0
    running_status = 0
    while cursor < len(track):
        delta, cursor = _read_vlq(track, cursor)
        tick += delta
        status = track[cursor]
        if status < 0x80:
            status = running_status
        else:
            cursor += 1
            running_status = status
        if status == 0xFF:
            meta_type = track[cursor]
            cursor += 1
            length, cursor = _read_vlq(track, cursor)
            cursor += length
            if meta_type == 0x2F:
                break
            continue
        command = status & 0xF0
        channel = status & 0x0F
        if command in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
            data1 = track[cursor]
            data2 = track[cursor + 1]
            cursor += 2
        elif command in (0xC0, 0xD0):
            data1 = track[cursor]
            data2 = 0
            cursor += 1
        else:
            raise ValueError(f"unsupported MIDI status {status:#x}")
        if command == 0xE0:
            bends.append(MidiBend(tick=tick, value=data1 | (data2 << 7), channel=channel))
            continue
        if command == 0xB0:
            ccs.append(MidiCC(tick=tick, control=data1, value=data2, channel=channel))
            continue
        key = (channel, data1)
        if command == 0x90 and data2 > 0:
            pending[key] = (tick, data2)
        elif command in (0x80, 0x90) and key in pending:
            start, velocity = pending.pop(key)
            notes.append(
                MidiNote(
                    tick=start,
                    note=data1,
                    velocity=velocity,
                    channel=channel,
                    duration_ticks=tick - start,
                )
            )
    notes.sort(key=lambda item: (item.tick, item.note, item.channel))
    bends.sort(key=lambda item: (item.tick, item.channel))
    ccs.sort(key=lambda item: (item.tick, item.control, item.channel))
    return notes, bends, ccs


def _iter_tracks(path: Path) -> list[bytes]:
    data = Path(path).read_bytes()
    if data[:4] != b"MThd":
        raise ValueError("not a Standard MIDI File")
    header_len = int.from_bytes(data[4:8], "big")
    n_tracks = int.from_bytes(data[10:12], "big")
    index = 8 + header_len
    tracks: list[bytes] = []
    for _ in range(n_tracks):
        if data[index : index + 4] != b"MTrk":
            raise ValueError("missing MIDI track")
        track_len = int.from_bytes(data[index + 4 : index + 8], "big")
        tracks.append(data[index + 8 : index + 8 + track_len])
        index += 8 + track_len
    return tracks


def read_midi(path: Path) -> list[MidiNote]:
    notes: list[MidiNote] = []
    for track in _iter_tracks(path):
        track_notes, _bends, _ccs = _parse_track(track)
        notes.extend(track_notes)
    notes.sort(key=lambda item: (item.tick, item.note, item.channel))
    return notes


def read_midi_performance(path: Path) -> tuple[list[MidiNote], list[MidiBend], list[MidiCC]]:
    notes: list[MidiNote] = []
    bends: list[MidiBend] = []
    ccs: list[MidiCC] = []
    for track in _iter_tracks(path):
        track_notes, track_bends, track_ccs = _parse_track(track)
        notes.extend(track_notes)
        bends.extend(track_bends)
        ccs.extend(track_ccs)
    notes.sort(key=lambda item: (item.tick, item.note, item.channel))
    bends.sort(key=lambda item: (item.tick, item.channel))
    ccs.sort(key=lambda item: (item.tick, item.control, item.channel))
    return notes, bends, ccs


def lanes_from_classifications(
    events: list[Classification] | tuple[Classification, ...],
    f0_frames: list[F0Frame] | tuple[F0Frame, ...] = (),
    tempo_bpm: float = DEFAULT_TEMPO_BPM,
    ticks_per_quarter: int = DEFAULT_PPQ,
) -> list[MidiLane]:
    drums = MidiLane(name="drums")
    melodic = MidiLane(name="melodic")
    expression = MidiLane(name="expression")
    for event in events:
        notes = notes_from_classification(
            event, tempo_bpm=tempo_bpm, ticks_per_quarter=ticks_per_quarter
        )
        if not notes:
            continue
        note = notes[0]
        if event.label in DRUM_NOTES:
            drums.notes.append(note)
            expression.ccs.append(
                MidiCC(
                    tick=note.tick,
                    control=11,
                    value=note.velocity,
                    channel=DRUM_CHANNEL,
                )
            )
            continue
        melodic.notes.append(note)
        if not any(cc.control == 101 for cc in melodic.ccs):
            melodic.ccs.extend(
                [
                    MidiCC(tick=0, control=101, value=0, channel=MELODIC_CHANNEL),
                    MidiCC(tick=0, control=100, value=0, channel=MELODIC_CHANNEL),
                    MidiCC(tick=0, control=6, value=int(PITCH_BEND_RANGE_SEMITONES), channel=MELODIC_CHANNEL),
                    MidiCC(tick=0, control=38, value=0, channel=MELODIC_CHANNEL),
                ]
            )
        start = event.time_sec
        end = event.time_sec + max(event.duration_sec, 0.03)
        base_note = note.note
        emitted_bend = False
        for frame in f0_frames:
            if not frame.voiced or frame.f0_hz is None:
                continue
            if frame.time_sec < start or frame.time_sec > end:
                continue
            midi_float = float(hz_to_midi(frame.f0_hz))
            cents = (midi_float - base_note) * 100.0
            melodic.bends.append(
                MidiBend(
                    tick=seconds_to_ticks(
                        frame.time_sec, tempo_bpm=tempo_bpm, ticks_per_quarter=ticks_per_quarter
                    ),
                    value=pitch_bend_from_cents(cents),
                    channel=MELODIC_CHANNEL,
                )
            )
            emitted_bend = True
        if not emitted_bend and event.f0_hz:
            _note, cents = midi_note_from_f0(event.f0_hz)
            melodic.bends.append(
                MidiBend(
                    tick=note.tick,
                    value=pitch_bend_from_cents(cents),
                    channel=MELODIC_CHANNEL,
                )
            )
        expression.ccs.append(
            MidiCC(
                tick=note.tick,
                control=11,
                value=note.velocity,
                channel=MELODIC_CHANNEL,
            )
        )
    return [drums, melodic, expression]


def export_session_midi(session_dir: Path) -> Path:
    from worker.process import process_session

    result = process_session(Path(session_dir))
    return Path(result["midi"])
