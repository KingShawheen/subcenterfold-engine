from __future__ import annotations

import numpy as np

from tests.synth import SR, decaying_tone, noise_burst, place, silence, sustained_tone
from worker.config import load_classes
from worker.ml.separator import classify_hit, classify_take, extract_features, separate_harmonic_percussive


def test_hpss_splits_click_from_hum() -> None:
    audio = silence(0.9)
    place(audio, noise_burst(0.04, peak=0.45, highpass_hz=2000.0, seed=9), 0.15)
    place(audio, sustained_tone(90.0, 0.4, peak=0.3), 0.4)
    separation = separate_harmonic_percussive(audio, SR)
    click = slice(int(0.15 * SR), int(0.22 * SR))
    hum = slice(int(0.5 * SR), int(0.7 * SR))
    perc_click = float(np.sqrt(np.mean(separation.percussive[click] ** 2)))
    harm_click = float(np.sqrt(np.mean(separation.harmonic[click] ** 2)))
    perc_hum = float(np.sqrt(np.mean(separation.percussive[hum] ** 2)))
    harm_hum = float(np.sqrt(np.mean(separation.harmonic[hum] ** 2)))
    assert perc_click > harm_click
    assert harm_hum > perc_hum


def test_confident_kick_emits_label() -> None:
    hit = decaying_tone(70.0, 0.1, peak=0.4)
    features = extract_features(hit, SR, 0.0, 0.1)
    result = classify_hit(features)
    classes = load_classes()
    assert result.confidence >= classes["confidence_threshold"]
    assert result.emit_midi is True
    assert result.label == "kick"


def test_quiet_ambiguous_hit_dry_passthrough() -> None:
    noise = noise_burst(0.05, peak=0.01, seed=3)
    features = extract_features(noise, SR, 0.0, 0.05)
    result = classify_hit(features)
    classes = load_classes()
    assert result.confidence < classes["confidence_threshold"]
    assert result.emit_midi is False
    assert result.label is None
    assert result.fallback_mode == "dry_passthrough_plus_envelope"


def test_classify_take_marks_low_confidence_as_dry() -> None:
    audio = silence(0.5)
    place(audio, noise_burst(0.04, peak=0.012, seed=4), 0.2)
    classified = classify_take(audio, SR)
    assert all(not event.emit_midi for event in classified.dry_passthrough)
    assert classified.midi_events == () or all(
        event.confidence >= load_classes()["confidence_threshold"] for event in classified.midi_events
    )
