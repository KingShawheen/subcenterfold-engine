"""Closed-loop mix critique. Proposes a patch; never applies mix changes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from worker.config import load_mix_targets
from worker.dsp.master_audit import audit_session
from worker.paths import assert_not_raw_dry, ensure_derived_dirs, session_layout

PATCH_NAME = "mix_targets.patch.json"


def _load_or_run_audit(session_dir: Path) -> dict[str, Any]:
    layout = session_layout(session_dir)
    report_path = layout["reports"] / "mix_audit.json"
    if not report_path.is_file():
        audit_session(session_dir)
    return json.loads(report_path.read_text(encoding="utf-8"))


def _gain_to_target(measured_lufs: float, target_lufs: float) -> float:
    return round(target_lufs - measured_lufs, 3)


def propose_mix_patch(session_dir: Path) -> dict[str, Any]:
    """Compare the latest audit to mix_targets.yaml and write a reviewable patch.

    configs/mix_targets.yaml is not modified. Mix WAVs are not rewritten.
    """
    session_dir = Path(session_dir)
    layout = ensure_derived_dirs(session_dir)
    raw_dry = layout["raw_dry"]
    before = raw_dry.read_bytes() if raw_dry.is_file() else None
    targets_path = Path(__file__).resolve().parents[2] / "configs" / "mix_targets.yaml"
    targets_before = targets_path.read_bytes()

    audit = _load_or_run_audit(session_dir)
    targets = load_mix_targets()
    ops: list[dict[str, Any]] = []
    mix_actions: list[dict[str, Any]] = []

    lufs = audit.get("integrated_lufs")
    target_lufs = float(targets["integrated_lufs_target"])
    tolerance = float(targets["integrated_lufs_tolerance"])
    if isinstance(lufs, (int, float)) and math.isfinite(float(lufs)):
        measured = float(lufs)
        if abs(measured - target_lufs) > tolerance:
            gain_db = _gain_to_target(measured, target_lufs)
            mix_actions.append(
                {
                    "action": "adjust_mix_gain_db",
                    "gain_db": gain_db,
                    "reason": (
                        f"integrated_lufs {measured:.2f} is outside "
                        f"{target_lufs:.2f}±{tolerance:.2f}"
                    ),
                    "applies_to": "mix bus only",
                    "raw_dry_untouched": True,
                }
            )

    true_peak = float(audit["true_peak_dbtp"])
    peak_max = float(targets["true_peak_dbtp_max"])
    if true_peak > peak_max:
        mix_actions.append(
            {
                "action": "set_true_peak_ceiling_dbtp",
                "ceiling_dbtp": peak_max,
                "measured_dbtp": true_peak,
                "reason": f"true_peak_dbtp {true_peak:.2f} exceeds {peak_max:.2f}",
                "applies_to": "mix bus only",
                "raw_dry_untouched": True,
            }
        )

    crest = float(audit["crest_factor_db"])
    crest_min = float(targets["crest_factor_db_min"])
    if crest < crest_min:
        mix_actions.append(
            {
                "action": "restore_crest_factor_db",
                "crest_factor_db_min": crest_min,
                "measured_db": crest,
                "reason": (
                    f"crest_factor_db {crest:.2f} is below {crest_min:.2f}; "
                    "reduce mix-bus limiting rather than squashing the dry vocal"
                ),
                "applies_to": "mix bus only",
                "raw_dry_untouched": True,
            }
        )

    if audit.get("stereo_correlation_applicable"):
        corr = float(audit["stereo_correlation"])
        corr_min = float(targets["stereo_correlation_min"])
        if corr < corr_min:
            mix_actions.append(
                {
                    "action": "check_stereo_polarity",
                    "measured_correlation": corr,
                    "stereo_correlation_min": corr_min,
                    "reason": f"stereo_correlation {corr:.3f} below {corr_min:.3f}",
                    "applies_to": "mix bus only",
                    "raw_dry_untouched": True,
                }
            )

    plosive_count = int(audit.get("plosive_count", 0))
    if plosive_count > 0:
        mix_actions.append(
            {
                "action": "propose_mix_deplosive",
                "plosive_count": plosive_count,
                "band_hz": [
                    float(targets["plosive_band_hz_min"]),
                    float(targets["plosive_band_hz_max"]),
                ],
                "reason": "low-frequency plosive energy detected on the audited mix",
                "applies_to": "mix bus only",
                "raw_dry_untouched": True,
            }
        )

    # Targets stay conservative. The patch records measured deltas for review
    # instead of rewriting configs/mix_targets.yaml.
    ops.append(
        {
            "op": "review",
            "path": "/integrated_lufs_target",
            "current": target_lufs,
            "measured": lufs,
            "proposed": target_lufs,
        }
    )
    ops.append(
        {
            "op": "review",
            "path": "/true_peak_dbtp_max",
            "current": peak_max,
            "measured": true_peak,
            "proposed": peak_max,
        }
    )

    patch = {
        "schema": "mix_targets.patch.v1",
        "applied": False,
        "mix_targets_yaml_mutated": False,
        "mix_wav_mutated": False,
        "raw_dry_mutated": False,
        "source_targets": "configs/mix_targets.yaml",
        "audit_report": "reports/mix_audit.json",
        "plosive_report": "reports/plosive_report.json",
        "source_wav": audit.get("source_wav"),
        "ops": ops,
        "mix_actions": mix_actions,
        "notes": [
            "Review this patch before any mix change.",
            "Hard quantization and auto-tune stay off.",
            "Dry vocal remains the phase reference.",
        ],
    }

    patch_path = layout["reports"] / PATCH_NAME
    assert_not_raw_dry(patch_path)
    text = json.dumps(patch, indent=2)
    if str(session_dir.resolve()) in text:
        raise RuntimeError("mix patch must not store absolute paths")
    patch_path.write_text(text, encoding="utf-8")

    if targets_path.read_bytes() != targets_before:
        raise RuntimeError("critique mutated configs/mix_targets.yaml")
    if before is not None and raw_dry.read_bytes() != before:
        raise RuntimeError("critique mutated immutable raw_dry.wav")
    return {
        "patch": f"reports/{PATCH_NAME}",
        "applied": False,
        "action_count": len(mix_actions),
    }
