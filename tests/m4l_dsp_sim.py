"""Offline stand-in for transient_gate.gendsp, used only by pytest.

The live callback runs the gen~ source. This simulator mirrors the same
one-pole envelope, hysteresis gate, and onset rule so synthetic fixtures
can check micro-timing without Max.
"""

from __future__ import annotations

import math

import numpy as np

ATTACK_MS = 1.5
RELEASE_MS = 70.0
OPEN_THRESH = 0.06
CLOSE_THRESH = 0.03
FAST_MS = 1.0
SLOW_MS = 22.0
ONSET_RATIO = 2.4
ONSET_FLOOR = 0.04


def _coeff(time_ms: float, sample_rate_hz: int) -> float:
    samples = max(time_ms * 0.001 * sample_rate_hz, 1.0)
    return math.exp(-1.0 / samples)


def follow_gate(
    samples: np.ndarray,
    sample_rate_hz: int = 48000,
) -> dict[str, np.ndarray]:
    mono = np.asarray(samples, dtype=np.float64).reshape(-1)
    atk = _coeff(ATTACK_MS, sample_rate_hz)
    rel = _coeff(RELEASE_MS, sample_rate_hz)
    fast_c = _coeff(FAST_MS, sample_rate_hz)
    slow_c = _coeff(SLOW_MS, sample_rate_hz)

    env = 0.0
    fast_env = 0.0
    slow_env = 0.0
    gate_state = 0.0
    prev_gate = 0.0

    dry = mono.copy()
    envelope = np.zeros_like(mono)
    onset = np.zeros_like(mono)
    gate = np.zeros_like(mono)
    fast = np.zeros_like(mono)

    for index, sample in enumerate(mono):
        rect = abs(float(sample))
        env = atk * env + (1.0 - atk) * rect if rect > env else rel * env + (1.0 - rel) * rect
        fast_env = (
            fast_c * fast_env + (1.0 - fast_c) * rect
            if rect > fast_env
            else rel * fast_env + (1.0 - rel) * rect
        )
        slow_env = slow_c * slow_env + (1.0 - slow_c) * rect
        if gate_state > 0.5:
            gate_state = 0.0 if env <= CLOSE_THRESH else 1.0
        else:
            gate_state = 1.0 if env >= OPEN_THRESH else 0.0
        rising = gate_state > 0.5 and prev_gate <= 0.5
        transient = fast_env > slow_env * ONSET_RATIO and fast_env >= ONSET_FLOOR
        onset[index] = 1.0 if rising and transient else 0.0
        prev_gate = gate_state
        envelope[index] = env
        gate[index] = gate_state
        fast[index] = fast_env

    return {
        "dry": dry,
        "envelope": envelope,
        "onset": onset,
        "gate": gate,
        "fast": fast,
    }


def onset_times(onset: np.ndarray, sample_rate_hz: int = 48000) -> list[float]:
    indexes = np.flatnonzero(onset > 0.5)
    return [float(index) / float(sample_rate_hz) for index in indexes]
