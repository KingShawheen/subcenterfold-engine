"""Minimal Standard MIDI File codec for contract tests.

This writes and reads already-decided note events. It does not extract MIDI
from audio and it does not invent notes for low-confidence classifications.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from worker.config import load_classes
from worker.ml.separator import Classification
from worker.paths import assert_not_raw_dry


@dataclass(frozen=True)
class MidiNote:
    tick: int
    note: int
    velocity: int
    channel: int = 0
    duration_ticks: int = 120


def notes_from_classification(result: Classification) -> list[MidiNote]:
    classes = load_classes()
    threshold = float(classes["confidence_threshold"])
    if result.confidence < threshold or not result.emit_midi or result.label is None:
        return []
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


def export_midi(notes: list[MidiNote], out_path: Path, ticks_per_quarter: int = 480) -> Path:
    out_path = Path(out_path)
    assert_not_raw_dry(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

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
    events.sort(key=lambda item: item[0])

    track = bytearray()
    last_tick = 0
    for tick, payload in events:
        track.extend(_vlq(tick - last_tick))
        track.extend(payload)
        last_tick = tick
    track.extend(_vlq(0))
    track.extend(b"\xff\x2f\x00")

    header = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big")
    header += (1).to_bytes(2, "big") + int(ticks_per_quarter).to_bytes(2, "big")
    chunk = b"MTrk" + len(track).to_bytes(4, "big") + bytes(track)
    out_path.write_bytes(header + chunk)
    return out_path


def read_midi(path: Path) -> list[MidiNote]:
    data = Path(path).read_bytes()
    if data[:4] != b"MThd":
        raise ValueError("not a Standard MIDI File")
    header_len = int.from_bytes(data[4:8], "big")
    index = 8 + header_len
    if data[index : index + 4] != b"MTrk":
        raise ValueError("missing MIDI track")
    track_len = int.from_bytes(data[index + 4 : index + 8], "big")
    track = data[index + 8 : index + 8 + track_len]

    notes: list[MidiNote] = []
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
    return notes


def export_session_midi(session_dir: Path) -> None:
    raise NotImplementedError(
        "audio-to-MIDI extraction is Milestone 2; export_midi writes explicit note events only"
    )
