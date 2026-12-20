"""Post-take mix/master audit: LUFS, true peak, crest, correlation, plosives.

Measurements are read-only. Reports land under reports/. raw_dry.wav is never
written. This module is offline Python DSP and is not used from the live
audio callback.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from worker.config import load_mix_targets
from worker.paths import RAW_DRY_NAME, assert_not_raw_dry, ensure_derived_dirs, session_layout

LUFS_OFFSET = -0.691
ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = -10.0
BLOCK_SEC = 0.400
BLOCK_OVERLAP = 0.75
TRUE_PEAK_OVERSAMPLE = 4
PLOSIVE_WINDOW_SEC = 0.030
PLOSIVE_HOP_SEC = 0.010
PLOSIVE_MIN_BAND_RATIO = 0.45
PLOSIVE_MIN_PEAK = 0.04
SILENCE_PEAK = 1e-12


@dataclass(frozen=True)
class PlosiveEvent:
    time_sec: float
    duration_sec: float
    peak: float
    band_ratio: float


@dataclass(frozen=True)
class MixAudit:
    source_wav: str
    sample_rate_hz: int
    channels: int
    frames: int
    duration_sec: float
    integrated_lufs: float
    true_peak_dbtp: float
    sample_peak_dbfs: float
    crest_factor_db: float
    stereo_correlation: float
    stereo_correlation_applicable: bool
    plosive_count: int
    plosives: tuple[PlosiveEvent, ...]
    targets: dict[str, Any]
    findings: tuple[str, ...]


def _as_2d(samples: np.ndarray) -> np.ndarray:
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError("audio must be mono or multi-channel")
    return array


def load_audio(wav_path: Path) -> tuple[np.ndarray, int]:
    data, sample_rate_hz = sf.read(Path(wav_path), dtype="float64", always_2d=True)
    return np.asarray(data, dtype=np.float64), int(sample_rate_hz)


def _k_weight_coeffs(sample_rate_hz: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """ITU-R BS.1770 K-weighting biquads, redesigned for the file sample rate."""
    fs = float(sample_rate_hz)

    # Stage 1: high-shelf pre-filter
    f0 = 1681.974450955533
    gain_db = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf_b = np.array(
        [
            (vh + vb * k / q + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0,
        ],
        dtype=np.float64,
    )
    shelf_a = np.array(
        [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        dtype=np.float64,
    )

    # Stage 2: RLB high-pass
    f0 = 38.13547087602444
    q = 0.5003270373238773
    k = math.tan(math.pi * f0 / fs)
    a0 = 1.0 + k / q + k * k
    hp_b = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    hp_a = np.array(
        [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        dtype=np.float64,
    )
    return (shelf_b, shelf_a), (hp_b, hp_a)


def _biquad(samples: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    y = np.empty_like(x)
    b0, b1, b2 = (float(b[0]), float(b[1]), float(b[2]))
    a1, a2 = (float(a[1]), float(a[2]))
    x1 = x2 = y1 = y2 = 0.0
    for index, xn in enumerate(x):
        yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        y[index] = yn
        x2 = x1
        x1 = float(xn)
        y2 = y1
        y1 = yn
    return y


def k_weight(samples: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    audio = _as_2d(samples)
    (shelf_b, shelf_a), (hp_b, hp_a) = _k_weight_coeffs(sample_rate_hz)
    weighted = np.empty_like(audio)
    for channel in range(audio.shape[1]):
        stage1 = _biquad(audio[:, channel], shelf_b, shelf_a)
        weighted[:, channel] = _biquad(stage1, hp_b, hp_a)
    return weighted


def _channel_weights(channels: int) -> np.ndarray:
    # BS.1770: L/R/C = 1.0. Extra channels use the surround weight 1.41.
    weights = np.ones(channels, dtype=np.float64)
    if channels > 2:
        weights[2:] = 1.41
    return weights


def _block_loudness(mean_squares: np.ndarray, weights: np.ndarray) -> float:
    weighted = float(np.dot(weights, mean_squares))
    if weighted <= 0.0:
        return float("-inf")
    return LUFS_OFFSET + 10.0 * math.log10(weighted)


def integrated_lufs(samples: np.ndarray, sample_rate_hz: int) -> float:
    """Gated integrated loudness (ITU-R BS.1770 / EBU R128 style)."""
    audio = _as_2d(samples)
    if audio.size == 0 or sample_rate_hz <= 0:
        return float("-inf")
    weighted = k_weight(audio, sample_rate_hz)
    block = max(1, int(round(BLOCK_SEC * sample_rate_hz)))
    hop = max(1, int(round(block * (1.0 - BLOCK_OVERLAP))))
    if weighted.shape[0] < block:
        mean_squares = np.mean(weighted * weighted, axis=0)
        return _block_loudness(mean_squares, _channel_weights(weighted.shape[1]))

    weights = _channel_weights(weighted.shape[1])
    block_ms: list[np.ndarray] = []
    block_lufs: list[float] = []
    for start in range(0, weighted.shape[0] - block + 1, hop):
        frame = weighted[start : start + block]
        mean_squares = np.mean(frame * frame, axis=0)
        block_ms.append(mean_squares)
        block_lufs.append(_block_loudness(mean_squares, weights))

    abs_idx = [i for i, loudness in enumerate(block_lufs) if loudness > ABSOLUTE_GATE_LUFS]
    if not abs_idx:
        return float("-inf")
    ungated = np.mean([block_ms[i] for i in abs_idx], axis=0)
    relative_gate = _block_loudness(ungated, weights) + RELATIVE_GATE_LU
    gated_idx = [i for i in abs_idx if block_lufs[i] > relative_gate]
    if not gated_idx:
        return float("-inf")
    gated = np.mean([block_ms[i] for i in gated_idx], axis=0)
    return _block_loudness(gated, weights)


def _upsample_true_peak(channel: np.ndarray, factor: int = TRUE_PEAK_OVERSAMPLE) -> float:
    x = np.asarray(channel, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    sample_peak = float(np.max(np.abs(x)))
    if x.size == 1:
        return sample_peak
    spectrum = np.fft.rfft(x)
    upsampled = np.fft.irfft(spectrum, n=x.size * factor) * float(factor)
    return max(sample_peak, float(np.max(np.abs(upsampled))))


def true_peak_dbtp(samples: np.ndarray) -> float:
    audio = _as_2d(samples)
    peak = 0.0
    for channel in range(audio.shape[1]):
        peak = max(peak, _upsample_true_peak(audio[:, channel]))
    return float(20.0 * math.log10(max(peak, SILENCE_PEAK)))


def sample_peak_dbfs(samples: np.ndarray) -> float:
    audio = _as_2d(samples)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return float(20.0 * math.log10(max(peak, SILENCE_PEAK)))


def crest_factor_db(samples: np.ndarray) -> float:
    audio = _as_2d(samples)
    if audio.size == 0:
        return 0.0
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio * audio)))
    if rms <= SILENCE_PEAK:
        return 0.0
    return float(20.0 * math.log10(max(peak, SILENCE_PEAK) / rms))


def stereo_correlation(samples: np.ndarray) -> tuple[float, bool]:
    audio = _as_2d(samples)
    if audio.shape[1] < 2:
        return 1.0, False
    left = audio[:, 0]
    right = audio[:, 1]
    if left.size == 0:
        return 0.0, True
    left_c = left - float(np.mean(left))
    right_c = right - float(np.mean(right))
    denom = float(np.linalg.norm(left_c) * np.linalg.norm(right_c))
    if denom <= SILENCE_PEAK:
        return 1.0 if float(np.max(np.abs(left - right))) <= 1e-9 else 0.0, True
    return float(np.dot(left_c, right_c) / denom), True


def _rbj_lowpass(sample_rate_hz: int, cutoff_hz: float, q: float = 0.7071067811865476) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * cutoff_hz / float(sample_rate_hz)
    alpha = math.sin(w0) / (2.0 * q)
    cosw = math.cos(w0)
    b = np.array([(1.0 - cosw) / 2.0, 1.0 - cosw, (1.0 - cosw) / 2.0], dtype=np.float64)
    a = np.array([1.0 + alpha, -2.0 * cosw, 1.0 - alpha], dtype=np.float64)
    return b / a[0], a / a[0]


def _rbj_highpass(sample_rate_hz: int, cutoff_hz: float, q: float = 0.7071067811865476) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * cutoff_hz / float(sample_rate_hz)
    alpha = math.sin(w0) / (2.0 * q)
    cosw = math.cos(w0)
    b = np.array([(1.0 + cosw) / 2.0, -(1.0 + cosw), (1.0 + cosw) / 2.0], dtype=np.float64)
    a = np.array([1.0 + alpha, -2.0 * cosw, 1.0 - alpha], dtype=np.float64)
    return b / a[0], a / a[0]


def _band_limited(mono: np.ndarray, sample_rate_hz: int, low_hz: float, high_hz: float) -> np.ndarray:
    if mono.size == 0:
        return mono
    nyquist = 0.5 * float(sample_rate_hz)
    low = min(max(low_hz, 1.0), nyquist * 0.45)
    high = min(max(high_hz, low + 1.0), nyquist * 0.90)
    hp_b, hp_a = _rbj_highpass(sample_rate_hz, low)
    lp_b, lp_a = _rbj_lowpass(sample_rate_hz, high)
    return _biquad(_biquad(mono, hp_b, hp_a), lp_b, lp_a)


def detect_plosives(
    samples: np.ndarray,
    sample_rate_hz: int,
    low_hz: float,
    high_hz: float,
) -> tuple[PlosiveEvent, ...]:
    audio = _as_2d(samples)
    mono = audio.mean(axis=1)
    if mono.size == 0 or sample_rate_hz <= 0:
        return ()
    band = _band_limited(mono, sample_rate_hz, low_hz, high_hz)
    window = max(1, int(round(PLOSIVE_WINDOW_SEC * sample_rate_hz)))
    hop = max(1, int(round(PLOSIVE_HOP_SEC * sample_rate_hz)))
    events: list[PlosiveEvent] = []
    active_start: int | None = None
    active_peak = 0.0
    active_ratio = 0.0

    def _close(end_index: int) -> None:
        nonlocal active_start, active_peak, active_ratio
        if active_start is None:
            return
        start_sec = active_start / sample_rate_hz
        duration = max(hop, end_index - active_start) / sample_rate_hz
        events.append(
            PlosiveEvent(
                time_sec=round(start_sec, 6),
                duration_sec=round(duration, 6),
                peak=round(active_peak, 6),
                band_ratio=round(active_ratio, 6),
            )
        )
        active_start = None
        active_peak = 0.0
        active_ratio = 0.0

    last_end = 0
    for start in range(0, max(1, mono.size - window + 1), hop):
        frame = mono[start : start + window]
        band_frame = band[start : start + window]
        broadband = float(np.sqrt(np.mean(frame * frame)))
        band_rms = float(np.sqrt(np.mean(band_frame * band_frame)))
        peak = float(np.max(np.abs(band_frame))) if band_frame.size else 0.0
        ratio = band_rms / max(broadband, SILENCE_PEAK)
        hit = (
            broadband >= 0.01
            and peak >= PLOSIVE_MIN_PEAK
            and ratio >= PLOSIVE_MIN_BAND_RATIO
        )
        if hit:
            if active_start is None:
                active_start = start
            active_peak = max(active_peak, peak)
            active_ratio = max(active_ratio, ratio)
            last_end = start + window
        elif active_start is not None:
            _close(last_end)
    if active_start is not None:
        _close(last_end)
    return tuple(events)


def resolve_audit_source(session_dir: Path) -> Path:
    """Prefer a printed mix; otherwise measure raw_dry.wav read-only."""
    layout = session_layout(session_dir)
    mixes_dir = layout["mixes"]
    candidates: list[Path] = []
    if mixes_dir.is_dir():
        candidates.extend(sorted(path for path in mixes_dir.glob("*.wav") if path.is_file()))
    stereo = []
    for path in candidates:
        info = sf.info(path)
        if int(info.channels) >= 2:
            stereo.append(path)
    if stereo:
        return stereo[0]
    preferred = mixes_dir / "dry_passthrough.wav"
    if preferred.is_file():
        return preferred
    if candidates:
        return candidates[0]
    raw_dry = layout["raw_dry"]
    if raw_dry.is_file():
        return raw_dry
    raise FileNotFoundError(f"missing mix WAV and {RAW_DRY_NAME}")


def _findings(audit_values: dict[str, Any], targets: dict[str, Any]) -> tuple[str, ...]:
    findings: list[str] = []
    lufs = float(audit_values["integrated_lufs"])
    target = float(targets["integrated_lufs_target"])
    tolerance = float(targets["integrated_lufs_tolerance"])
    if math.isfinite(lufs) and abs(lufs - target) > tolerance:
        findings.append(
            f"integrated_lufs {lufs:.2f} outside {target:.2f}±{tolerance:.2f}"
        )
    true_peak = float(audit_values["true_peak_dbtp"])
    peak_max = float(targets["true_peak_dbtp_max"])
    if true_peak > peak_max:
        findings.append(f"true_peak_dbtp {true_peak:.2f} exceeds {peak_max:.2f}")
    crest = float(audit_values["crest_factor_db"])
    crest_min = float(targets["crest_factor_db_min"])
    if crest < crest_min:
        findings.append(f"crest_factor_db {crest:.2f} below {crest_min:.2f}")
    if audit_values["stereo_correlation_applicable"]:
        corr = float(audit_values["stereo_correlation"])
        corr_min = float(targets["stereo_correlation_min"])
        if corr < corr_min:
            findings.append(f"stereo_correlation {corr:.3f} below {corr_min:.3f}")
    if int(audit_values["plosive_count"]) > 0:
        findings.append(f"plosive_count {audit_values['plosive_count']}")
    return tuple(findings)


def measure_mix(samples: np.ndarray, sample_rate_hz: int, source_wav: str) -> MixAudit:
    audio = _as_2d(samples)
    targets = load_mix_targets()
    lufs = integrated_lufs(audio, sample_rate_hz)
    peak_dbtp = true_peak_dbtp(audio)
    peak_dbfs = sample_peak_dbfs(audio)
    crest = crest_factor_db(audio)
    corr, corr_applicable = stereo_correlation(audio)
    plosives = detect_plosives(
        audio,
        sample_rate_hz,
        float(targets["plosive_band_hz_min"]),
        float(targets["plosive_band_hz_max"]),
    )
    values = {
        "integrated_lufs": lufs,
        "true_peak_dbtp": peak_dbtp,
        "crest_factor_db": crest,
        "stereo_correlation": corr,
        "stereo_correlation_applicable": corr_applicable,
        "plosive_count": len(plosives),
    }
    frames = int(audio.shape[0])
    duration = frames / float(sample_rate_hz) if sample_rate_hz else 0.0
    return MixAudit(
        source_wav=source_wav,
        sample_rate_hz=int(sample_rate_hz),
        channels=int(audio.shape[1]),
        frames=frames,
        duration_sec=round(duration, 6),
        integrated_lufs=round(lufs, 4) if math.isfinite(lufs) else lufs,
        true_peak_dbtp=round(peak_dbtp, 4),
        sample_peak_dbfs=round(peak_dbfs, 4),
        crest_factor_db=round(crest, 4),
        stereo_correlation=round(corr, 6),
        stereo_correlation_applicable=corr_applicable,
        plosive_count=len(plosives),
        plosives=plosives,
        targets={
            "integrated_lufs_target": float(targets["integrated_lufs_target"]),
            "integrated_lufs_tolerance": float(targets["integrated_lufs_tolerance"]),
            "true_peak_dbtp_max": float(targets["true_peak_dbtp_max"]),
            "crest_factor_db_min": float(targets["crest_factor_db_min"]),
            "stereo_correlation_min": float(targets["stereo_correlation_min"]),
            "plosive_band_hz_min": float(targets["plosive_band_hz_min"]),
            "plosive_band_hz_max": float(targets["plosive_band_hz_max"]),
        },
        findings=_findings(values, targets),
    )


def _relative_source_name(session_dir: Path, source: Path) -> str:
    session_dir = Path(session_dir).resolve()
    source = Path(source).resolve()
    try:
        return source.relative_to(session_dir).as_posix()
    except ValueError:
        return source.name


def _write_json(path: Path, payload: dict[str, Any], session_dir: Path) -> Path:
    assert_not_raw_dry(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2)
    resolved = str(Path(session_dir).resolve())
    if resolved in text:
        raise RuntimeError("audit report must not store absolute paths")
    path.write_text(text, encoding="utf-8")
    return path


def audit_session(session_dir: Path) -> dict[str, Any]:
    session_dir = Path(session_dir)
    layout = ensure_derived_dirs(session_dir)
    raw_dry = layout["raw_dry"]
    before = raw_dry.read_bytes() if raw_dry.is_file() else None

    source = resolve_audit_source(session_dir)
    samples, sample_rate_hz = load_audio(source)
    source_name = _relative_source_name(session_dir, source)
    audit = measure_mix(samples, sample_rate_hz, source_name)

    mix_report = {
        "source_wav": audit.source_wav,
        "sample_rate_hz": audit.sample_rate_hz,
        "channels": audit.channels,
        "frames": audit.frames,
        "duration_sec": audit.duration_sec,
        "integrated_lufs": audit.integrated_lufs,
        "true_peak_dbtp": audit.true_peak_dbtp,
        "sample_peak_dbfs": audit.sample_peak_dbfs,
        "crest_factor_db": audit.crest_factor_db,
        "stereo_correlation": audit.stereo_correlation,
        "stereo_correlation_applicable": audit.stereo_correlation_applicable,
        "plosive_count": audit.plosive_count,
        "targets": audit.targets,
        "findings": list(audit.findings),
        "raw_dry_mutated": False,
        "measurement": {
            "lufs": "ITU-R BS.1770 K-weighted gated integrated loudness",
            "true_peak": "4x FFT-oversampled peak, dBTP",
            "crest_factor": "sample peak / RMS, dB",
            "stereo_correlation": "Pearson L/R; mono sources report applicable=false",
            "plosives": "20-80 Hz band-ratio bursts",
        },
    }
    plosive_report = {
        "source_wav": audit.source_wav,
        "band_hz": [
            audit.targets["plosive_band_hz_min"],
            audit.targets["plosive_band_hz_max"],
        ],
        "count": audit.plosive_count,
        "events": [asdict(event) for event in audit.plosives],
    }
    mix_path = _write_json(layout["reports"] / "mix_audit.json", mix_report, session_dir)
    plosive_path = _write_json(
        layout["reports"] / "plosive_report.json", plosive_report, session_dir
    )

    if before is not None and raw_dry.read_bytes() != before:
        raise RuntimeError("audit mutated immutable raw_dry.wav")
    return {
        "source_wav": audit.source_wav,
        "mix_audit": "reports/mix_audit.json",
        "plosive_report": "reports/plosive_report.json",
        "integrated_lufs": audit.integrated_lufs,
        "true_peak_dbtp": audit.true_peak_dbtp,
        "crest_factor_db": audit.crest_factor_db,
        "stereo_correlation": audit.stereo_correlation,
        "plosive_count": audit.plosive_count,
        "paths": {
            "mix_audit": str(mix_path.name),
            "plosive_report": str(plosive_path.name),
        },
    }
