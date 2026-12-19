"""Phase-alignment contract. Dry vocal audio is the phase reference.

Milestone 1 provides a read-only polarity/correlation check for tests.
Time-shifting, sub synthesis, and bus alignment remain Milestone 4 work.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from worker.config import load_mix_targets


@dataclass(frozen=True)
class PhaseCheck:
    correlation: float
    inverted: bool
    dry_is_reference: bool
    aligned: bool


def _as_mono(samples: np.ndarray) -> np.ndarray:
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim == 2:
        array = array.mean(axis=1)
    return array.reshape(-1)


def check_phase_against_dry(dry: np.ndarray, candidate: np.ndarray) -> PhaseCheck:
    """Read-only polarity check. Does not mutate either buffer."""
    dry_mono = _as_mono(dry)
    cand_mono = _as_mono(candidate)
    n = min(dry_mono.size, cand_mono.size)
    if n == 0:
        return PhaseCheck(
            correlation=0.0,
            inverted=False,
            dry_is_reference=True,
            aligned=False,
        )
    dry_slice = dry_mono[:n]
    cand_slice = cand_mono[:n]
    dry_norm = float(np.linalg.norm(dry_slice))
    cand_norm = float(np.linalg.norm(cand_slice))
    if dry_norm == 0.0 or cand_norm == 0.0:
        correlation = 0.0
    else:
        correlation = float(np.dot(dry_slice, cand_slice) / (dry_norm * cand_norm))
    inverted = correlation < 0.0
    targets = load_mix_targets()
    return PhaseCheck(
        correlation=correlation,
        inverted=inverted,
        dry_is_reference=bool(targets.get("dry_vocal_is_phase_reference", True)),
        aligned=correlation > 0.0,
    )


def align_sub_to_kick(dry: np.ndarray, sub: np.ndarray) -> None:
    raise NotImplementedError(
        "sub/kick phase alignment DSP is Milestone 4; use check_phase_against_dry for the M1 contract"
    )
