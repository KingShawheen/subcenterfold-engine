from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class SessionManifest:
    session_id: str
    raw_wav: str
    sample_rate_hz: int
    channels: int
    peak_dbfs: float
    dc_offset: float
    clipped: bool


def inspect_wav(wav_path: Path, session_id: str) -> SessionManifest:
    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    dc_offset = float(np.mean(mono))
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    peak_dbfs = float(20.0 * np.log10(max(peak, 1e-12)))
    return SessionManifest(
        session_id=session_id,
        raw_wav=str(wav_path.resolve()),
        sample_rate_hz=int(sr),
        channels=int(data.shape[1]),
        peak_dbfs=peak_dbfs,
        dc_offset=dc_offset,
        clipped=peak >= 0.999,
    )


def write_manifest(manifest: SessionManifest, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "session.json"
    target.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    return target


def validate_capture(manifest: SessionManifest, rig: dict | None = None) -> list[str]:
    """Return capture warnings. Inspection never mutates the source WAV."""
    from worker.config import load_rig

    rig = rig or load_rig()
    issues: list[str] = []
    if manifest.sample_rate_hz != int(rig["sample_rate_hz"]):
        issues.append(
            f"sample_rate_hz {manifest.sample_rate_hz} != {rig['sample_rate_hz']}"
        )
    if manifest.channels != int(rig["channels"]):
        issues.append(f"channels {manifest.channels} != {rig['channels']}")
    if manifest.clipped:
        issues.append("clipped peaks detected")
    if abs(manifest.dc_offset) > 0.01:
        issues.append(f"dc_offset {manifest.dc_offset:.6f} exceeds 0.01")
    peak_min = float(rig["target_peak_dbfs_min"])
    peak_max = float(rig["target_peak_dbfs_max"])
    if not (peak_min <= manifest.peak_dbfs <= peak_max):
        issues.append(
            f"peak_dbfs {manifest.peak_dbfs:.2f} outside [{peak_min}, {peak_max}]"
        )
    return issues


def ingest_wav(wav_path: Path, session_dir: Path, session_id: str) -> SessionManifest:
    """Copy a drop-folder WAV into the session as raw_dry.wav if absent.

    Never overwrites an existing raw_dry.wav and never writes back to wav_path.
    """
    from worker.paths import RAW_DRY_NAME, ensure_derived_dirs

    wav_path = Path(wav_path)
    layout = ensure_derived_dirs(session_dir)
    raw_dry = layout["raw_dry"]
    source_bytes = wav_path.read_bytes()
    if raw_dry.exists():
        if raw_dry.resolve() != wav_path.resolve() and raw_dry.read_bytes() != source_bytes:
            raise FileExistsError(f"refusing to overwrite immutable {RAW_DRY_NAME}")
    elif wav_path.resolve() != raw_dry.resolve():
        raw_dry.write_bytes(source_bytes)
    if wav_path.read_bytes() != source_bytes:
        raise RuntimeError("watch-folder ingest mutated the source WAV")
    inspect_target = raw_dry if raw_dry.exists() else wav_path
    return inspect_wav(inspect_target, session_id=session_id)


def watch_drop_folder(drop_dir: Path, sessions_root: Path) -> list[Path]:
    """Inspect WAVs in drop_dir and emit session manifests. Source files stay untouched."""
    drop_dir = Path(drop_dir)
    sessions_root = Path(sessions_root)
    written: list[Path] = []
    for wav_path in sorted(drop_dir.glob("*.wav")):
        before = wav_path.read_bytes()
        session_id = wav_path.stem
        session_dir = sessions_root / session_id
        manifest = ingest_wav(wav_path, session_dir=session_dir, session_id=session_id)
        written.append(write_manifest(manifest, session_dir / "reports"))
        if wav_path.read_bytes() != before:
            raise RuntimeError(f"watch folder mutated source WAV: {wav_path}")
    return written

