"""Two-stage beatbox separation and confidence-gated classification.

Stage 1 splits percussive transients from sustained harmonic energy with
median-filter HPSS. Stage 2 labels events from DSP features. Hits below the
classes.yaml confidence threshold dry-passthrough and emit no MIDI.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from worker.config import load_classes
from worker.dsp.onset_f0 import (
    DEFAULT_HOP,
    DEFAULT_N_FFT,
    F0Frame,
    OnsetEvent,
    detect_onsets,
    load_mono,
    median_voiced_f0,
    track_f0,
)
from worker.paths import assert_not_raw_dry


PERCUSSIVE_LABELS = (
    "kick",
    "snare",
    "inward_k",
    "hat_closed",
    "hat_open",
    "lip_roll",
    "click",
)
HARMONIC_LABELS = ("sub_hum", "melodic_vox", "vocal_fx")


@dataclass(frozen=True)
class Classification:
    label: str | None
    confidence: float
    fallback_mode: str
    emit_midi: bool
    time_sec: float = 0.0
    duration_sec: float = 0.0
    peak: float = 0.0
    f0_hz: float | None = None
    lane: str = "dry"


@dataclass(frozen=True)
class SeparationResult:
    sample_rate_hz: int
    percussive: np.ndarray
    harmonic: np.ndarray
    residual: np.ndarray


@dataclass(frozen=True)
class ClassifiedTake:
    separation: SeparationResult
    events: tuple[Classification, ...]
    dry_passthrough: tuple[Classification, ...]
    midi_events: tuple[Classification, ...]


def _stft_complex(samples: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    mono = np.asarray(samples, dtype=np.float64).reshape(-1)
    window = np.hanning(n_fft).astype(np.float64)
    pad = n_fft // 2
    padded = np.pad(mono, (pad, pad), mode="constant")
    n_frames = 1 + max(0, (padded.size - n_fft) // hop_length)
    spec = np.empty((n_fft // 2 + 1, n_frames), dtype=np.complex128)
    for index in range(n_frames):
        start = index * hop_length
        frame = padded[start : start + n_fft] * window
        spec[:, index] = np.fft.rfft(frame, n=n_fft)
    return spec


def _istft(spec: np.ndarray, hop_length: int, length: int) -> np.ndarray:
    n_fft = (spec.shape[0] - 1) * 2
    window = np.hanning(n_fft).astype(np.float64)
    pad = n_fft // 2
    n_frames = spec.shape[1]
    out_len = pad + n_frames * hop_length + n_fft
    acc = np.zeros(out_len, dtype=np.float64)
    win_acc = np.zeros(out_len, dtype=np.float64)
    for index in range(n_frames):
        start = index * hop_length
        frame = np.fft.irfft(spec[:, index], n=n_fft).real * window
        acc[start : start + n_fft] += frame
        win_acc[start : start + n_fft] += window * window
    nonzero = win_acc > 1e-8
    acc[nonzero] /= win_acc[nonzero]
    recovered = acc[pad : pad + length]
    if recovered.size < length:
        recovered = np.pad(recovered, (0, length - recovered.size))
    return recovered[:length]


def _median_filter_time(magnitude: np.ndarray, width: int) -> np.ndarray:
    radius = max(1, width // 2)
    padded = np.pad(magnitude, ((0, 0), (radius, radius)), mode="edge")
    out = np.empty_like(magnitude)
    for index in range(magnitude.shape[1]):
        out[:, index] = np.median(padded[:, index : index + width], axis=1)
    return out


def _median_filter_freq(magnitude: np.ndarray, width: int) -> np.ndarray:
    radius = max(1, width // 2)
    padded = np.pad(magnitude, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(magnitude)
    for index in range(magnitude.shape[0]):
        out[index, :] = np.median(padded[index : index + width, :], axis=0)
    return out


def separate_harmonic_percussive(
    samples: np.ndarray,
    sample_rate_hz: int,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP,
) -> SeparationResult:
    mono = np.asarray(samples, dtype=np.float64).reshape(-1)
    spec = _stft_complex(mono, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(spec)
    harmonic_mag = _median_filter_time(magnitude, width=17)
    percussive_mag = _median_filter_freq(magnitude, width=17)
    denom = harmonic_mag * harmonic_mag + percussive_mag * percussive_mag + 1e-12
    harmonic_mask = (harmonic_mag * harmonic_mag) / denom
    percussive_mask = (percussive_mag * percussive_mag) / denom
    harmonic = _istft(spec * harmonic_mask, hop_length=hop_length, length=mono.size)
    percussive = _istft(spec * percussive_mask, hop_length=hop_length, length=mono.size)
    residual = mono - harmonic - percussive
    return SeparationResult(
        sample_rate_hz=int(sample_rate_hz),
        percussive=percussive,
        harmonic=harmonic,
        residual=residual,
    )


def _band_ratio(magnitude: np.ndarray, freqs: np.ndarray, low: float, high: float) -> float:
    total = float(np.sum(magnitude) + 1e-12)
    mask = (freqs >= low) & (freqs < high)
    return float(np.sum(magnitude[mask]) / total)


def extract_features(
    samples: np.ndarray,
    sample_rate_hz: int,
    start_sec: float,
    duration_sec: float,
) -> dict[str, float]:
    mono = np.asarray(samples, dtype=np.float64).reshape(-1)
    start = int(max(0, round(start_sec * sample_rate_hz)))
    length = int(max(32, round(max(duration_sec, 0.02) * sample_rate_hz)))
    window = mono[start : min(mono.size, start + length)]
    if window.size < 32:
        window = np.pad(window, (0, 32 - window.size))
    spectrum = np.abs(np.fft.rfft(window * np.hanning(window.size)))
    freqs = np.fft.rfftfreq(window.size, d=1.0 / sample_rate_hz)
    mag_sum = float(np.sum(spectrum) + 1e-12)
    centroid = float(np.sum(freqs * spectrum) / mag_sum)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(window).astype(np.float64)))))
    peak = float(np.max(np.abs(window)))
    rms = float(np.sqrt(np.mean(window * window) + 1e-12))
    return {
        "centroid_hz": centroid,
        "zcr": zcr,
        "peak": peak,
        "rms": rms,
        "low_ratio": _band_ratio(spectrum, freqs, 20.0, 180.0),
        "mid_ratio": _band_ratio(spectrum, freqs, 180.0, 2500.0),
        "high_ratio": _band_ratio(spectrum, freqs, 5000.0, sample_rate_hz / 2.0),
        "duration_sec": float(duration_sec),
    }


def _score_label(label: str, features: dict[str, float], f0_hz: float | None) -> float:
    centroid = features["centroid_hz"]
    duration = features["duration_sec"]
    low = features["low_ratio"]
    high = features["high_ratio"]
    zcr = features["zcr"]
    peak = features["peak"]
    if peak < 0.02:
        return 0.05

    if label == "kick":
        return float(np.clip(0.25 + 0.7 * low + 0.2 * (centroid < 400) - 0.3 * high, 0.0, 1.0))
    if label == "snare":
        mid = 1.0 if 700.0 <= centroid <= 4500.0 else 0.2
        return float(np.clip(0.2 + 0.45 * mid + 0.25 * zcr + 0.15 * (0.03 <= duration <= 0.18), 0.0, 1.0))
    if label == "inward_k":
        short = 1.0 if duration <= 0.06 else 0.25
        return float(np.clip(0.15 + 0.4 * short + 0.25 * (800 <= centroid <= 3500) + 0.15 * zcr, 0.0, 1.0))
    if label == "hat_closed":
        return float(np.clip(0.15 + 0.55 * high + 0.25 * (duration <= 0.045) + 0.1 * (centroid > 5000), 0.0, 1.0))
    if label == "hat_open":
        return float(np.clip(0.15 + 0.5 * high + 0.25 * (0.045 < duration <= 0.18) + 0.1 * (centroid > 4500), 0.0, 1.0))
    if label == "click":
        return float(np.clip(0.2 + 0.45 * (duration <= 0.03) + 0.2 * zcr + 0.1 * (centroid > 1500), 0.0, 1.0))
    if label == "lip_roll":
        return float(np.clip(0.1 + 0.3 * (0.08 <= duration <= 0.35) + 0.2 * zcr, 0.0, 1.0))
    if label == "sub_hum":
        voiced = 0.7 if f0_hz is not None and f0_hz < 150.0 else 0.1
        return float(np.clip(0.15 + voiced + 0.2 * low + 0.15 * (duration >= 0.12), 0.0, 1.0))
    if label == "melodic_vox":
        voiced = 0.7 if f0_hz is not None and f0_hz >= 150.0 else 0.1
        return float(np.clip(0.15 + voiced + 0.15 * (duration >= 0.1) + 0.1 * features["mid_ratio"], 0.0, 1.0))
    if label == "vocal_fx":
        return float(np.clip(0.2 + 0.2 * zcr + 0.15 * high, 0.0, 1.0))
    return 0.1


def classify_features(
    features: dict[str, float],
    f0_hz: float | None = None,
    allowed: tuple[str, ...] | None = None,
) -> Classification:
    classes = load_classes()
    labels = list(allowed or classes["classes"])
    threshold = float(classes["confidence_threshold"])
    fallback = str(classes["fallback_mode"])
    scored = sorted(
        ((label, _score_label(label, features, f0_hz)) for label in labels),
        key=lambda item: item[1],
        reverse=True,
    )
    best_label, best_score = scored[0]
    runner_up = scored[1][1] if len(scored) > 1 else 0.0
    confidence = float(np.clip(best_score * (0.65 + 0.35 * (best_score - runner_up + 0.15)), 0.0, 1.0))
    emit = confidence >= threshold
    return Classification(
        label=best_label if emit else None,
        confidence=confidence,
        fallback_mode=fallback,
        emit_midi=emit,
        peak=float(features.get("peak", 0.0)),
        f0_hz=f0_hz,
        lane="midi" if emit else "dry",
    )


def classify_hit(features: object | None = None) -> Classification:
    """Classify a hit. Missing features stay below threshold and emit no MIDI."""
    classes = load_classes()
    if not isinstance(features, dict):
        return Classification(
            label=None,
            confidence=0.0,
            fallback_mode=str(classes["fallback_mode"]),
            emit_midi=False,
        )
    f0_hz = features.get("f0_hz")
    numeric = {key: float(value) for key, value in features.items() if key != "f0_hz"}
    return classify_features(numeric, f0_hz=None if f0_hz is None else float(f0_hz))


def _decay_duration(samples: np.ndarray, sample_rate_hz: int, start_sec: float, max_sec: float = 0.25) -> float:
    start = int(max(0, round(start_sec * sample_rate_hz)))
    end = min(samples.size, start + int(max_sec * sample_rate_hz))
    window = np.abs(samples[start:end])
    if window.size == 0:
        return 0.03
    peak = float(np.max(window)) + 1e-12
    below = np.where(window < 0.2 * peak)[0]
    if below.size == 0:
        return window.size / float(sample_rate_hz)
    return max(0.015, float(below[0]) / float(sample_rate_hz))


def _harmonic_segments(
    harmonic: np.ndarray,
    sample_rate_hz: int,
    f0_frames: list[F0Frame],
    hop_length: int = DEFAULT_HOP,
) -> list[tuple[float, float]]:
    envelope = []
    times = []
    for index in range(0, harmonic.size, hop_length):
        frame = harmonic[index : index + hop_length]
        envelope.append(float(np.sqrt(np.mean(frame * frame) + 1e-12)))
        times.append(index / float(sample_rate_hz))
    env = np.asarray(envelope, dtype=np.float64)
    if env.size == 0:
        return []
    thresh = max(0.01, 0.2 * float(np.max(env)))
    segments: list[tuple[float, float]] = []
    active = False
    start = 0.0
    for time_sec, value, frame in zip(times, env, f0_frames + [F0Frame(times[-1], None, False, 0.0)]):
        voiced = bool(getattr(frame, "voiced", False))
        on = value >= thresh and voiced
        if on and not active:
            active = True
            start = time_sec
        elif not on and active:
            active = False
            if time_sec - start >= 0.08:
                segments.append((start, time_sec))
    if active and times:
        end = times[-1] + hop_length / float(sample_rate_hz)
        if end - start >= 0.08:
            segments.append((start, end))
    return segments


def classify_take(
    samples: np.ndarray,
    sample_rate_hz: int,
    separation: SeparationResult | None = None,
    percussive_onsets: list[OnsetEvent] | None = None,
    f0_frames: list[F0Frame] | None = None,
) -> ClassifiedTake:
    separation = separation or separate_harmonic_percussive(samples, sample_rate_hz)
    percussive_onsets = percussive_onsets or detect_onsets(separation.percussive, sample_rate_hz)
    f0_frames = f0_frames or track_f0(separation.harmonic, sample_rate_hz)

    events: list[Classification] = []
    for onset in percussive_onsets:
        duration = _decay_duration(separation.percussive, sample_rate_hz, onset.time_sec)
        features = extract_features(separation.percussive, sample_rate_hz, onset.time_sec, duration)
        result = classify_features(features, f0_hz=None, allowed=PERCUSSIVE_LABELS)
        events.append(
            Classification(
                label=result.label,
                confidence=result.confidence,
                fallback_mode=result.fallback_mode,
                emit_midi=result.emit_midi,
                time_sec=onset.time_sec,
                duration_sec=duration,
                peak=onset.peak,
                f0_hz=None,
                lane=result.lane,
            )
        )

    for start, end in _harmonic_segments(separation.harmonic, sample_rate_hz, f0_frames):
        duration = end - start
        f0_hz = median_voiced_f0(f0_frames, start, end)
        features = extract_features(separation.harmonic, sample_rate_hz, start, duration)
        result = classify_features(features, f0_hz=f0_hz, allowed=HARMONIC_LABELS)
        events.append(
            Classification(
                label=result.label,
                confidence=result.confidence,
                fallback_mode=result.fallback_mode,
                emit_midi=result.emit_midi,
                time_sec=start,
                duration_sec=duration,
                peak=float(features["peak"]),
                f0_hz=f0_hz,
                lane=result.lane,
            )
        )

    events.sort(key=lambda item: item.time_sec)
    dry = tuple(event for event in events if not event.emit_midi)
    midi = tuple(event for event in events if event.emit_midi)
    return ClassifiedTake(
        separation=separation,
        events=tuple(events),
        dry_passthrough=dry,
        midi_events=midi,
    )


def write_stems(separation: SeparationResult, stems_dir: Path) -> dict[str, Path]:
    stems_dir = Path(stems_dir)
    stems_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    mapping = {
        "percussive": separation.percussive,
        "harmonic": separation.harmonic,
        "residual": separation.residual,
    }
    for name, buffer in mapping.items():
        path = stems_dir / f"{name}.wav"
        assert_not_raw_dry(path)
        sf.write(path, np.asarray(buffer, dtype=np.float32), separation.sample_rate_hz, subtype="PCM_24")
        written[name] = path
    return written


def separate_and_classify(wav_path: object) -> ClassifiedTake:
    samples, sample_rate_hz = load_mono(Path(str(wav_path)))
    return classify_take(samples, sample_rate_hz)
