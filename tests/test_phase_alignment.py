from __future__ import annotations

import numpy as np
import pytest

from worker.config import load_mix_targets
from worker.dsp.phase_align import align_sub_to_kick, check_phase_against_dry


def test_mix_targets_keep_dry_as_phase_reference() -> None:
    targets = load_mix_targets()
    assert targets["dry_vocal_is_phase_reference"] is True
    assert targets["sub_band_hz_min"] == 30
    assert targets["sub_band_hz_max"] == 90


def test_identical_buffers_are_in_phase() -> None:
    dry = np.array([0.0, 0.5, -0.25, 0.1], dtype=np.float64)
    candidate = dry.copy()
    result = check_phase_against_dry(dry, candidate)
    assert result.dry_is_reference is True
    assert result.inverted is False
    assert result.aligned is True
    assert result.correlation == pytest.approx(1.0)
    np.testing.assert_array_equal(dry, candidate)


def test_inverted_candidate_is_not_aligned() -> None:
    dry = np.array([0.0, 0.4, -0.2, 0.3], dtype=np.float64)
    candidate = -dry
    result = check_phase_against_dry(dry, candidate)
    assert result.inverted is True
    assert result.aligned is False
    assert result.correlation == pytest.approx(-1.0)


def test_phase_check_does_not_mutate_inputs() -> None:
    dry = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    candidate = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    dry_before = dry.copy()
    cand_before = candidate.copy()
    check_phase_against_dry(dry, candidate)
    np.testing.assert_array_equal(dry, dry_before)
    np.testing.assert_array_equal(candidate, cand_before)


def test_alignment_dsp_is_milestone_4_stub() -> None:
    dry = np.zeros(8)
    with pytest.raises(NotImplementedError, match="Milestone 4"):
        align_sub_to_kick(dry, dry)
