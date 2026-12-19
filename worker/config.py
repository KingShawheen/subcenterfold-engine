"""Load YAML configs shipped with the repository."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"config {name} must be a mapping")
    return data


def load_rig() -> dict[str, Any]:
    return load_yaml("rig.yaml")


def load_classes() -> dict[str, Any]:
    return load_yaml("classes.yaml")


def load_mix_targets() -> dict[str, Any]:
    return load_yaml("mix_targets.yaml")
