"""Session layout helpers. Raw takes stay immutable."""

from __future__ import annotations

from pathlib import Path

RAW_DRY_NAME = "raw_dry.wav"
DERIVED_DIRS = ("stems", "midi", "mixes", "reports")


def session_layout(session_dir: Path) -> dict[str, Path]:
    session_dir = Path(session_dir)
    layout = {
        "session_dir": session_dir,
        "raw_dry": session_dir / RAW_DRY_NAME,
    }
    for name in DERIVED_DIRS:
        layout[name] = session_dir / name
    return layout


def ensure_derived_dirs(session_dir: Path) -> dict[str, Path]:
    layout = session_layout(session_dir)
    layout["session_dir"].mkdir(parents=True, exist_ok=True)
    for name in DERIVED_DIRS:
        layout[name].mkdir(parents=True, exist_ok=True)
    return layout


def assert_not_raw_dry(path: Path) -> None:
    if Path(path).name == RAW_DRY_NAME:
        raise ValueError("refusing to overwrite immutable raw_dry.wav")
