from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def sine_wav(tmp_path: Path) -> Path:
    sr = 48000
    t = np.arange(sr // 10, dtype=np.float32) / sr
    samples = (0.2 * np.sin(2 * np.pi * 80.0 * t)).astype(np.float32)
    path = tmp_path / "drop" / "take.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, sr, subtype="PCM_24")
    return path
