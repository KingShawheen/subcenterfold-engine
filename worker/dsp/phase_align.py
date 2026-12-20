"""Phase-alignment contract. Dry vocal audio is the phase reference.

check_phase_against_dry is a read-only polarity/correlation check.
align_sub_to_kick returns a delayed/polarity-corrected copy of the sub
candidate and never mutates the dry buffer.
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


@dataclass(frozen=True)
class SubAlignResult:
    delay_samples: int
    inverted: bool
    correlation: float
    aligned: bool
    dry_is_reference: bool
    aligned_sub: np.ndarray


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


def _fft_xcorr(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Linear cross-correlation in numpy.correlate(..., mode='full') layout."""
    n_ref = int(reference.size)
    n_cand = int(candidate.size)
    n = n_ref + n_cand - 1
    n_fft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(reference, n_fft) * np.conj(np.fft.rfft(candidate, n_fft))
    circular = np.fft.irfft(spec, n_fft)
    # irfft lag 0 sits at index 0; negative lags wrap to the tail.
    negative = circular[-(n_cand - 1) :] if n_cand > 1 else circular[:0]
    positive = circular[:n_ref]
    return np.concatenate([negative, positive])


def _shift(samples: np.ndarray, delay_samples: int) -> np.ndarray:
    out = np.zeros_like(samples)
    if delay_samples == 0:
        return samples.copy()
    if delay_samples > 0:
        if delay_samples < samples.size:
            out[delay_samples:] = samples[:-delay_samples]
        return out
    advance = -delay_samples
    if advance < samples.size:
        out[:-advance] = samples[advance:]
    return out


def align_sub_to_kick(dry: np.ndarray, sub: np.ndarray) -> SubAlignResult:
    """Align a parallel sub candidate to the dry vocal/kick reference.

    Returns a new aligned_sub buffer. Input arrays are not mutated.
    """
    dry_mono = _as_mono(dry)
    sub_mono = _as_mono(sub)
    targets = load_mix_targets()
    dry_is_reference = bool(targets.get("dry_vocal_is_phase_reference", True))
    if dry_mono.size == 0 or sub_mono.size == 0:
        return SubAlignResult(
            delay_samples=0,
            inverted=False,
            correlation=0.0,
            aligned=False,
            dry_is_reference=dry_is_reference,
            aligned_sub=sub_mono.copy(),
        )

    n = min(dry_mono.size, sub_mono.size)
    dry_slice = dry_mono[:n]
    sub_slice = sub_mono[:n]
    corr = _fft_xcorr(dry_slice, sub_slice)
    peak_index = int(np.argmax(np.abs(corr)))
    delay = peak_index - (n - 1)
    inverted = bool(corr[peak_index] < 0.0)
    aligned = -sub_slice if inverted else sub_slice.copy()
    aligned = _shift(aligned, delay)
    check = check_phase_against_dry(dry_slice, aligned)
    return SubAlignResult(
        delay_samples=int(delay),
        inverted=inverted,
        correlation=float(check.correlation),
        aligned=bool(check.aligned),
        dry_is_reference=dry_is_reference,
        aligned_sub=aligned,
    )
