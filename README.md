# Centerfold Sub (`centerfold-audio`)

Real-time and post-take beatbox-to-production engine for Ableton Live 12 & Max for Live: keep dry vocal transients centerfold while layering phase-aligned sub-bass, MIDI extraction, and automated mix audits.

Centerfold Sub (`centerfold-audio`) is an open-source audio engineering and AI-orchestration toolkit built for beatboxers, vocalists, and producers who want studio-grade low end without losing human pocket. Unlike rigid vocal-to-MIDI triggers that flatten wild articulations into stock hits, it uses a two-speed architecture.

## Two-Speed Architecture
- **Live / Low-Latency Lane (Max for Live + DSP):** Transient gating, envelope following, pitch/F0 tracking, and OSC/MIDI routing to Drum Racks and synths with zero LLM dependency in the audio callback.
- **Deep / Post-Take Lane (Python + Watch Folder):** Confidence-gated beatbox articulation classification (with dry passthrough fallback on uncertain hits), multi-lane `.mid` export, transient/harmonic stem prep, and LUFS/phase/crest-factor mix audits.

## Centerfold Bus Philosophy
Keep un-quantized vocal takes front and center while reinforcing kicks, sub-bass (30–90 Hz), and harmonic beds cleanly. The engine is designed to be benchmarked across coding agents (Antigravity/Gemini, Grok Build, etc.) via reproducible specs and tests.

## Quick Start
1. Ensure Python 3.11+ and Ableton Live 12 + Max for Live are available.
2. Review `BEATBOX_ENGINE_SPEC.md` and `CONTRIBUTING.md`.
3. Run `pytest` to verify baseline contracts before wiring live OSC/MIDI ports.
4. After `record-prep`, run `python3 -m worker.cli process <session_dir>` to write stems, multi-lane MIDI, a dry passthrough mix, and `reports/process.json`.
5. Run `python3 -m worker.cli audit <session_dir>` to write `reports/mix_audit.json`, `reports/plosive_report.json`, and a proposed `reports/mix_targets.patch.json`. Mix targets are not applied automatically. `raw_dry.wav` stays immutable.
6. Run `python3 benchmarks/run_shootout_eval.py` to score the spec deliverables from synthetic 48 kHz fixtures. That report does not claim a Dubler comparison.
7. Review `m4l/README.md` for the Max for Live bridge sources and Live 12 build steps. `.amxd` / `.als` files are saved by Max and Live, not generated as placeholders.
