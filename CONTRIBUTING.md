# Contributing to Centerfold Sub (`centerfold-audio`)

Thanks for helping build a beatbox-to-production engine where the **human vocal performance stays the centerfold**.

## Architecture Rules (Read First)
1. **No AI in the audio callback:** Keep real-time gating, envelope following, and MIDI/OSC routing in Max for Live (`gen~` / C++ / lock-free queues).
2. **Preserve the pocket:** Do not introduce hard auto-quantize or forced pitch-snap defaults that erase wild lip rolls, inward K snares, or melodic throat bends.
3. **Dry fallback on uncertainty:** Low-confidence classifier outputs must pass dry audio through rather than emitting guessed MIDI notes.
4. **Never mutate raw takes:** Keep `raw_dry.wav` immutable; write derived outputs under `stems/`, `midi/`, `mixes/`, and `reports/`.

## Good Areas to Contribute
- **DSP & M4L:** `transient_gate.gendsp`, `osc_midi_router.js`, phase/polarity alignment checks for sub/kick reinforcement.
- **ML & Datasets:** Articulation labeling tools, confidence calibration, fixture tests (48 kHz / 24-bit mono WAV).
- **DAW & Audit:** Ableton Live 12 bus templates, LUFS/true-peak/crest/correlation audit scripts, diffable preset patches.
- **Packs (Separate Scope):** Personal mic profiles or Drum Rack presets belong in `packs/`, not core engine PRs.
