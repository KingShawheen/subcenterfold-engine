"""Calibrate the DSP classifier from optional labeled features.

Milestone 2 ships a deterministic heuristic classifier that does not need
weights. Training writes a local JSON summary under models/, which is
gitignored and never required for `process`.
"""

from __future__ import annotations

import json
from pathlib import Path

from worker.config import CONFIG_DIR, load_classes


def train_classifier(dataset_dir: Path | None = None, out_dir: Path | None = None) -> Path:
    classes = load_classes()
    out_dir = Path(out_dir) if out_dir is not None else CONFIG_DIR.parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "kind": "heuristic_dsp",
        "confidence_threshold": float(classes["confidence_threshold"]),
        "fallback_mode": str(classes["fallback_mode"]),
        "classes": list(classes["classes"]),
        "dataset_dir": None if dataset_dir is None else Path(dataset_dir).name,
        "weights_required": False,
    }
    path = out_dir / "classifier.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path
