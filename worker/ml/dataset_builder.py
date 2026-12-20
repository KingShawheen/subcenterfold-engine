"""Import local WAV datasets for later classifier calibration.

Only copies audio and writes a relative-path manifest. No personal metadata
is recorded.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def import_dataset(source: Path, dest: Path) -> Path:
    source = Path(source)
    dest = Path(dest)
    if not source.exists():
        raise FileNotFoundError(f"dataset source does not exist: {source}")
    dest.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    wavs = sorted(source.rglob("*.wav")) if source.is_dir() else [source]
    for wav_path in wavs:
        relative = wav_path.name if source.is_file() else wav_path.relative_to(source).as_posix()
        if Path(relative).is_absolute() or relative.startswith(".."):
            raise ValueError("dataset import stores relative WAV names only")
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wav_path, target)
        copied.append(relative)
    manifest = dest / "dataset.json"
    manifest.write_text(
        json.dumps({"files": copied, "count": len(copied)}, indent=2),
        encoding="utf-8",
    )
    return manifest
