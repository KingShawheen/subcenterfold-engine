# Project Codename: SUBCENTERFOLD — Beatbox-to-Production Engine (Spec & Shootout Brief)

**Version:** 1.0.0  
**Target Host:** macOS (Apple Silicon — Ableton Live 12 + Max for Live + External Python/Native Worker)  
**Primary Capture Hardware:** Shure MV7 / MV7+ (USB-C, Manual Mode, all onboard DSP/HPF/limiting OFF, targeting -18 to -12 dBFS peaks on hard kicks; 48 kHz / 24-bit mono WAV)  
**Secondary / Field Capture:** Røde VideoMic NTG (-20 dB pad, slightly off-axis) -> Android USB-C 48 kHz / 24-bit WAV import queue  
**Core Thesis:** Outperform Dubler by treating the human beatboxer as the **centerfold**, not a disposable MIDI trigger. Keep un-quantized dry vocal transients and melodic phrasing intact while synthesizing phase-coherent parallel sub-bass, kick reinforcement, harmonic beds, and stem/MIDI layers.

## 1. Competitive Bar & Non-Negotiable Principles
1. **No AI in the Sub-10 ms Audio Callback:** Audio I/O, ring buffers, gating, envelope following, and MIDI/OSC dispatch live in native/Max for Live DSP (`gen~` / C++ / lock-free queues).
2. **Preserve the Pocket:** Never hard-quantize or auto-tune away wild lip rolls, inward K snares, micro-swing, or melodic throat bends by default.
3. **Dual-Speed Architecture:** Real-time M4L/DSP lane + deep Python/watch-folder post-take lane.
4. **Zero Silent Mutation of Raw Takes:** Preserve immutable `raw_dry.wav` alongside `stems/`, `midi/`, `mixes/`, and `reports/`.

## 2. System Topology & File Layout
subcenterfold/
├── README.md
├── pyproject.toml
├── configs/
│   ├── rig.yaml
│   ├── classes.yaml
│   └── mix_targets.yaml
├── m4l/
│   ├── SubCenterfold_Bridge.amxd
│   ├── src/
│   │   ├── osc_midi_router.js
│   │   └── transient_gate.gendsp
│   └── templates/
│       └── Centerfold_12.als
├── worker/
│   ├── capture/watch_folder.py
│   ├── dsp/{onset_f0.py,phase_align.py,master_audit.py}
│   ├── ml/{dataset_builder.py,train_classifier.py,separator.py}
│   ├── midi/exporter.py
│   └── loop/critique_diff.py
├── tests/{test_latency_contract.py,test_phase_alignment.py,test_midi_roundtrip.py}
└── benchmarks/run_shootout_eval.py

## 3. Core Functional Modules
- **A. Capture & Ingestion:** Watch drop folder for 48 kHz / 24-bit mono WAVs; validate SR, DC offset, clipping; emit `session.json`.
- **B. Two-Stage Beatbox Separation & Classification:** Split percussive transients from sustained hums; classify custom hits with dry passthrough fallback below confidence threshold.
- **C. MIDI & Expressive Control Extraction:** Multi-lane `.mid` with velocity, micro-timing, pitch bend/glide, and CC lanes.
- **D. Parallel Synthesis & Centerfold Bus:** Dry vocal hero, kick reinforcement, phase-checked sub/harmonic bed (30-90 Hz), stem prints.
- **E. Closed-Loop Mix/Master Critique:** LUFS, true peak, crest factor, stereo correlation, plosive report, and diffable `mix_targets.patch.json` proposals.

## 4. Integration Contracts (OSC / MIDI / CLI)
- OSC: `/sf/onset`, `/sf/pitch`, `/sf/session/done`
- CLI: `record-prep`, `dataset import`, `train`, `process`, `audit`

## 5. Shootout Deliverables & Scoring (100 pts)
1. Working repository skeleton
2. Max for Live bridge prototype
3. Custom classifier & confidence gating
4. Parallel sub/kick phase-alignment & mix audit tool
5. Trade-off & failure-mode log

## 6. Execution Order
Milestone 1 (scaffold + configs + watch folder + tests) -> Milestone 2 (onset/F0 + classifier + MIDI) -> Milestone 3 (M4L bridge + Live 12 template) -> Milestone 4 (audit + A/B loop + benchmark report).
