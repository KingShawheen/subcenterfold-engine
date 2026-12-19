"""Milestone 2 stub: two-stage beatbox separation and classification.

Low-confidence hits dry-passthrough. This stub never guesses MIDI notes.
"""

from __future__ import annotations

from dataclasses import dataclass

from worker.config import load_classes


@dataclass(frozen=True)
class Classification:
    label: str | None
    confidence: float
    fallback_mode: str
    emit_midi: bool


def classify_hit(_features: object | None = None) -> Classification:
    classes = load_classes()
    return Classification(
        label=None,
        confidence=0.0,
        fallback_mode=str(classes["fallback_mode"]),
        emit_midi=False,
    )


def separate_and_classify(_wav_path: object) -> Classification:
    return classify_hit()
