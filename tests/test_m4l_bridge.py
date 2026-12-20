from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.m4l_dsp_sim import follow_gate, onset_times
from tests.synth import decaying_tone, place, silence
from worker.live_contract import (
    AUTO_TUNE_DEFAULT,
    CONFIDENCE_THRESHOLD,
    HARD_QUANTIZE_DEFAULT,
    OSC_ADDRESSES,
    OSC_ONSET,
    OSC_PITCH,
    OSC_SESSION_DONE,
)
from worker.midi.exporter import DRUM_NOTES, seconds_to_ticks


def _read(repo_root: Path, *parts: str) -> str:
    return (repo_root.joinpath(*parts)).read_text(encoding="utf-8")


def test_m4l_sources_publish_osc_contracts(repo_root: Path) -> None:
    router = _read(repo_root, "m4l", "src", "osc_midi_router.js")
    patch = _read(repo_root, "m4l", "src", "BRIDGE_PATCH.md")
    template = _read(repo_root, "m4l", "templates", "Centerfold_12.md")
    for address in OSC_ADDRESSES:
        assert address in router
        assert address in patch
        assert address in template
    assert OSC_ONSET == "/sf/onset"
    assert OSC_PITCH == "/sf/pitch"
    assert OSC_SESSION_DONE == "/sf/session/done"


def test_gen_dry_path_is_passthrough_hero(repo_root: Path) -> None:
    gendsp = _read(repo_root, "m4l", "src", "transient_gate.gendsp")
    assert "out1 = x;" in gendsp
    assert "Dry path stays the hero" in gendsp
    audio = silence(0.05)
    place(audio, decaying_tone(70.0, 0.04, peak=0.4), 0.01)
    rendered = follow_gate(audio)
    np.testing.assert_array_equal(rendered["dry"], audio)


def test_synthetic_onset_keeps_microtiming() -> None:
    audio = silence(0.6)
    hit_t = 0.213
    place(audio, decaying_tone(70.0, 0.08, peak=0.45), hit_t)
    times = onset_times(follow_gate(audio)["onset"])
    assert times, "expected an unquantized onset from the synthetic kick"
    detected = times[0]
    assert abs(detected - hit_t) < 0.02
    sixteenth = 0.125
    next_sixteenth = 0.250
    assert abs(detected - sixteenth) > 0.05
    assert abs(detected - next_sixteenth) > 0.02
    assert seconds_to_ticks(detected) != seconds_to_ticks(sixteenth)


def test_router_preserves_pocket_and_confidence_gate(repo_root: Path) -> None:
    router = _read(repo_root, "m4l", "src", "osc_midi_router.js")
    gendsp = _read(repo_root, "m4l", "src", "transient_gate.gendsp")
    assert "var HARD_QUANTIZE = 0;" in router
    assert "var AUTO_TUNE = 0;" in router
    assert "var CONFIDENCE_THRESHOLD = 0.65;" in router
    assert "dry_passthrough" in router
    assert "basenameOnly" in router
    assert HARD_QUANTIZE_DEFAULT is False
    assert AUTO_TUNE_DEFAULT is False
    assert CONFIDENCE_THRESHOLD == 0.65
    lowered = gendsp.lower()
    assert "no quantization" in lowered
    assert "no pitch snap" in lowered
    assert "snap_to_grid" not in lowered
    assert "hard_quantize = 1" not in lowered
    for label, note in DRUM_NOTES.items():
        assert f"{label}: {note}" in router


def test_session_done_uses_filenames_only(repo_root: Path) -> None:
    router = _read(repo_root, "m4l", "src", "osc_midi_router.js")
    template = _read(repo_root, "m4l", "templates", "Centerfold_12.md")
    assert "filenames only" in router.lower() or "filename" in router
    assert "raw_dry.wav" in router
    assert "filename" in template
    assert "/Users/" not in router
    assert "/home/" not in router


def test_host_binaries_are_not_fake_placeholders(repo_root: Path) -> None:
    amxd = repo_root / "m4l" / "SubCenterfold_Bridge.amxd"
    als = repo_root / "m4l" / "templates" / "Centerfold_12.als"
    readme = _read(repo_root, "m4l", "README.md")
    assert not amxd.exists()
    assert not als.exists()
    assert "Placeholder binaries are not committed" in readme
    assert "Build `SubCenterfold_Bridge.amxd`" in readme
    assert "Build `Centerfold_12.als`" in readme


def test_m4l_sources_stay_off_the_offline_worker(repo_root: Path) -> None:
    sources = [
        repo_root / "m4l" / "src" / "osc_midi_router.js",
        repo_root / "m4l" / "src" / "transient_gate.gendsp",
    ]
    for path in sources:
        text = path.read_text(encoding="utf-8").lower()
        assert "import " not in text
        assert "numpy" not in text
        assert "soundfile" not in text
        assert "worker." not in text
