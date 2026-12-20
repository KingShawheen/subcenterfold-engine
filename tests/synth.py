"""Synthetic 48 kHz fixtures generated at test time. No committed WAVs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000


def write_wav(path: Path, samples: np.ndarray, sample_rate_hz: int = SR) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(samples, dtype=np.float32), sample_rate_hz, subtype="PCM_24")
    return path


def silence(duration_sec: float, sample_rate_hz: int = SR) -> np.ndarray:
    return np.zeros(int(round(duration_sec * sample_rate_hz)), dtype=np.float64)


def place(dest: np.ndarray, source: np.ndarray, time_sec: float, sample_rate_hz: int = SR) -> None:
    start = int(round(time_sec * sample_rate_hz))
    end = min(dest.size, start + source.size)
    dest[start:end] += source[: end - start]


def decaying_tone(
    freq_hz: float,
    duration_sec: float,
    peak: float = 0.35,
    sample_rate_hz: int = SR,
) -> np.ndarray:
    n = int(round(duration_sec * sample_rate_hz))
    t = np.arange(n, dtype=np.float64) / sample_rate_hz
    envelope = np.exp(-t * 28.0)
    return (peak * envelope * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float64)


def noise_burst(
    duration_sec: float,
    peak: float = 0.3,
    highpass_hz: float | None = None,
    sample_rate_hz: int = SR,
    seed: int = 7,
) -> np.ndarray:
    n = int(round(duration_sec * sample_rate_hz))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, n)
    if highpass_hz:
        spectrum = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)
        spectrum[freqs < highpass_hz] = 0.0
        noise = np.fft.irfft(spectrum, n=n)
    t = np.arange(n, dtype=np.float64) / sample_rate_hz
    envelope = np.exp(-t * 40.0)
    scaled = noise * envelope
    max_abs = float(np.max(np.abs(scaled))) + 1e-12
    return (peak * scaled / max_abs).astype(np.float64)


def sustained_tone(
    freq_hz: float,
    duration_sec: float,
    peak: float = 0.28,
    sample_rate_hz: int = SR,
) -> np.ndarray:
    n = int(round(duration_sec * sample_rate_hz))
    t = np.arange(n, dtype=np.float64) / sample_rate_hz
    fade = min(int(0.02 * sample_rate_hz), n // 4)
    envelope = np.ones(n, dtype=np.float64)
    if fade > 0:
        envelope[:fade] = np.linspace(0.0, 1.0, fade)
        envelope[-fade:] = np.linspace(1.0, 0.0, fade)
    return (peak * envelope * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float64)


def glide_tone(
    start_hz: float,
    end_hz: float,
    duration_sec: float,
    peak: float = 0.28,
    sample_rate_hz: int = SR,
) -> np.ndarray:
    n = int(round(duration_sec * sample_rate_hz))
    t = np.arange(n, dtype=np.float64) / sample_rate_hz
    freqs = np.linspace(start_hz, end_hz, n)
    phase = 2.0 * np.pi * np.cumsum(freqs) / sample_rate_hz
    fade = min(int(0.02 * sample_rate_hz), n // 4)
    envelope = np.ones(n, dtype=np.float64)
    if fade > 0:
        envelope[:fade] = np.linspace(0.0, 1.0, fade)
        envelope[-fade:] = np.linspace(1.0, 0.0, fade)
    return (peak * envelope * np.sin(phase)).astype(np.float64)


def mixed_take(sample_rate_hz: int = SR) -> tuple[np.ndarray, dict[str, float]]:
    audio = silence(1.6, sample_rate_hz)
    kick_t = 0.213
    snare_t = 0.571
    hum_t = 0.92
    place(audio, decaying_tone(70.0, 0.12, peak=0.4, sample_rate_hz=sample_rate_hz), kick_t, sample_rate_hz)
    place(audio, noise_burst(0.08, peak=0.32, sample_rate_hz=sample_rate_hz, seed=11), snare_t, sample_rate_hz)
    place(audio, sustained_tone(82.0, 0.38, peak=0.3, sample_rate_hz=sample_rate_hz), hum_t, sample_rate_hz)
    peak = float(np.max(np.abs(audio))) + 1e-12
    audio = 0.35 * audio / peak
    return audio, {"kick": kick_t, "snare": snare_t, "hum": hum_t}
