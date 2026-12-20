"""Post-take onset detection and F0 tracking.

This module is offline Python DSP for the watch-folder / process lane.
It is not used from the live audio callback. Defaults preserve micro-timing
and continuous pitch; nothing here hard-quantizes onsets or snaps F0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from worker.config import load_mix_targets, load_rig


DEFAULT_N_FFT = 1024
DEFAULT_HOP = 256
F0_MIN_HZ = 40.0
F0_MAX_HZ = 800.0


@dataclass(frozen=True)
class OnsetEvent:
    sample_index: int
    time_sec: float
    strength: float
    peak: float


@dataclass(frozen=True)
class F0Frame:
    time_sec: float
    f0_hz: float | None
    voiced: bool
    confidence: float


@dataclass(frozen=True)
class OnsetF0Track:
    sample_rate_hz: int
    hop_length: int
    onsets: tuple[OnsetEvent, ...]
    f0_frames: tuple[F0Frame, ...]
    hard_quantize: bool
    auto_tune: bool


def load_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(Path(wav_path), dtype="float32", always_2d=True)
    mono = np.asarray(data.mean(axis=1), dtype=np.float64)
    return mono, int(sr)


def _as_mono(samples: np.ndarray) -> np.ndarray:
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim == 2:
        array = array.mean(axis=1)
    return array.reshape(-1)


def stft_magnitude(
    samples: np.ndarray,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP,
) -> np.ndarray:
    mono = _as_mono(samples)
    if mono.size == 0:
        return np.zeros((n_fft // 2 + 1, 0), dtype=np.float64)
    window = np.hanning(n_fft).astype(np.float64)
    pad = n_fft // 2
    padded = np.pad(mono, (pad, pad), mode="constant")
    n_frames = 1 + max(0, (padded.size - n_fft) // hop_length)
    spec = np.empty((n_fft // 2 + 1, n_frames), dtype=np.float64)
    for index in range(n_frames):
        start = index * hop_length
        frame = padded[start : start + n_fft] * window
        spec[:, index] = np.abs(np.fft.rfft(frame, n=n_fft))
    return spec


def spectral_flux(magnitude: np.ndarray) -> np.ndarray:
    if magnitude.size == 0 or magnitude.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)
    diff = np.diff(magnitude, axis=1, prepend=magnitude[:, :1])
    flux = np.maximum(diff, 0.0).sum(axis=0)
    peak = float(np.max(flux)) if flux.size else 0.0
    if peak > 0.0:
        flux = flux / peak
    return flux


def _peak_pick(
    envelope: np.ndarray,
    hop_length: int,
    sample_rate_hz: int,
    min_interval_sec: float = 0.03,
) -> list[int]:
    if envelope.size == 0:
        return []
    median = float(np.median(envelope))
    mad = float(np.median(np.abs(envelope - median))) + 1e-9
    threshold = median + 2.5 * mad
    threshold = max(threshold, 0.08)
    min_frames = max(1, int(round(min_interval_sec * sample_rate_hz / hop_length)))
    peaks: list[int] = []
    last = -min_frames
    for index in range(1, envelope.size - 1):
        value = float(envelope[index])
        if value < threshold:
            continue
        if value < float(envelope[index - 1]) or value < float(envelope[index + 1]):
            continue
        if index - last < min_frames:
            if peaks and value > float(envelope[peaks[-1]]):
                peaks[-1] = index
                last = index
            continue
        peaks.append(index)
        last = index
    return peaks


def detect_onsets(
    samples: np.ndarray,
    sample_rate_hz: int,
    hop_length: int = DEFAULT_HOP,
    n_fft: int = DEFAULT_N_FFT,
) -> list[OnsetEvent]:
    """Detect onsets at analysis-frame resolution. Times are not quantized."""
    mono = _as_mono(samples)
    magnitude = stft_magnitude(mono, n_fft=n_fft, hop_length=hop_length)
    flux = spectral_flux(magnitude)
    frame_peaks = _peak_pick(flux, hop_length=hop_length, sample_rate_hz=sample_rate_hz)
    events: list[OnsetEvent] = []
    for frame_index in frame_peaks:
        sample_index = int(min(mono.size - 1, max(0, frame_index * hop_length)))
        window = mono[sample_index : min(mono.size, sample_index + n_fft)]
        peak = float(np.max(np.abs(window))) if window.size else 0.0
        events.append(
            OnsetEvent(
                sample_index=sample_index,
                time_sec=sample_index / float(sample_rate_hz),
                strength=float(flux[frame_index]),
                peak=peak,
            )
        )
    return events


def _autocorr_f0(frame: np.ndarray, sample_rate_hz: int) -> tuple[float | None, float]:
    if frame.size < 32:
        return None, 0.0
    windowed = frame * np.hanning(frame.size)
    windowed = windowed - float(np.mean(windowed))
    energy = float(np.dot(windowed, windowed))
    if energy < 1e-10:
        return None, 0.0
    corr = np.correlate(windowed, windowed, mode="full")[frame.size - 1 :]
    corr = corr / (corr[0] + 1e-12)
    min_lag = max(2, int(sample_rate_hz / F0_MAX_HZ))
    max_lag = min(frame.size - 2, int(sample_rate_hz / F0_MIN_HZ))
    if max_lag <= min_lag:
        return None, 0.0
    best_lag = None
    best_peak = -1.0
    for candidate in range(min_lag + 1, max_lag):
        value = float(corr[candidate])
        if value < float(corr[candidate - 1]) or value < float(corr[candidate + 1]):
            continue
        if value > best_peak:
            best_peak = value
            best_lag = candidate
    if best_lag is None:
        return None, 0.0
    lag = best_lag
    peak = best_peak
    if peak < 0.35:
        return None, peak
    if 1 <= lag < corr.size - 1:
        left, center, right = float(corr[lag - 1]), float(corr[lag]), float(corr[lag + 1])
        denom = left - 2.0 * center + right
        if abs(denom) > 1e-12:
            lag = lag + 0.5 * (left - right) / denom
    f0 = float(sample_rate_hz) / float(lag)
    if f0 < F0_MIN_HZ or f0 > F0_MAX_HZ:
        return None, peak
    return f0, peak


def track_f0(
    samples: np.ndarray,
    sample_rate_hz: int,
    hop_length: int = DEFAULT_HOP,
    frame_length: int = 4096,
) -> list[F0Frame]:
    """Track continuous F0. Unvoiced frames stay None; pitch is never snapped."""
    mono = _as_mono(samples)
    if mono.size == 0:
        return []
    frames: list[F0Frame] = []
    n_frames = 1 + max(0, (mono.size - 1) // hop_length)
    for index in range(n_frames):
        start = index * hop_length
        frame = mono[start : start + frame_length]
        if frame.size < frame_length:
            frame = np.pad(frame, (0, frame_length - frame.size))
        f0, confidence = _autocorr_f0(frame, sample_rate_hz)
        frames.append(
            F0Frame(
                time_sec=start / float(sample_rate_hz),
                f0_hz=f0,
                voiced=f0 is not None,
                confidence=float(max(0.0, confidence)),
            )
        )
    return frames


def hz_to_midi(f0_hz: float) -> float:
    return 69.0 + 12.0 * np.log2(max(f0_hz, 1e-9) / 440.0)


def track_onset_f0(
    wav_path: Path,
    samples: np.ndarray | None = None,
    sample_rate_hz: int | None = None,
) -> OnsetF0Track:
    targets = load_mix_targets()
    hard_quantize = bool(targets.get("hard_quantize_default", False))
    auto_tune = bool(targets.get("auto_tune_default", False))
    if hard_quantize or auto_tune:
        raise RuntimeError("hard quantization and auto-tune defaults must stay off")

    if samples is None or sample_rate_hz is None:
        samples, sample_rate_hz = load_mono(Path(wav_path))
    rig = load_rig()
    expected_sr = int(rig["sample_rate_hz"])
    if int(sample_rate_hz) != expected_sr:
        raise ValueError(f"expected {expected_sr} Hz audio, got {sample_rate_hz}")

    onsets = detect_onsets(samples, int(sample_rate_hz))
    f0_frames = track_f0(samples, int(sample_rate_hz))
    return OnsetF0Track(
        sample_rate_hz=int(sample_rate_hz),
        hop_length=DEFAULT_HOP,
        onsets=tuple(onsets),
        f0_frames=tuple(f0_frames),
        hard_quantize=False,
        auto_tune=False,
    )


def median_voiced_f0(frames: list[F0Frame] | tuple[F0Frame, ...], start_sec: float, end_sec: float) -> float | None:
    values = [
        float(frame.f0_hz)
        for frame in frames
        if frame.voiced and frame.f0_hz is not None and start_sec <= frame.time_sec <= end_sec
    ]
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))
