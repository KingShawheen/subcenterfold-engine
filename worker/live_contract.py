"""Live-lane contract: the sub-10 ms callback stays native DSP with zero AI."""

from __future__ import annotations

from worker.config import load_rig

LIVE_CALLBACK_ALLOWS_AI = False
LIVE_CALLBACK_LANE = "max_for_live_dsp"
FORBIDDEN_CALLBACK_IMPORTS = (
    "torch",
    "tensorflow",
    "onnxruntime",
    "openai",
    "anthropic",
    "sklearn",
    "transformers",
)
OSC_ONSET = "/sf/onset"
OSC_PITCH = "/sf/pitch"
OSC_SESSION_DONE = "/sf/session/done"
OSC_ADDRESSES = (OSC_ONSET, OSC_PITCH, OSC_SESSION_DONE)
CONFIDENCE_THRESHOLD = 0.65
HARD_QUANTIZE_DEFAULT = False
AUTO_TUNE_DEFAULT = False


def max_live_callback_latency_ms() -> float:
    return float(load_rig()["max_live_callback_latency_ms"])


def live_callback_uses_ai() -> bool:
    return LIVE_CALLBACK_ALLOWS_AI
