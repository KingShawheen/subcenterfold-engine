# Ableton Live 12 template: Centerfold_12

This document is the Live 12 routing and template description for Milestone 3.
Author `Centerfold_12.als` in Ableton Live 12 from this map. Do not commit a fake `.als`.

## Session defaults

- Host: Ableton Live 12 + Max for Live
- Sample rate: 48 kHz
- Bit depth: 24-bit capture, 32-bit mix
- Buffer: 128 samples preferred (2.67 ms); 256 samples maximum (5.33 ms). Stay under the 10 ms live callback budget.
- Tempo: 120 BPM as a session default only. Clips stay unwarped.
- Record quantization: Off
- Clip warp on the dry vocal: Off
- Groove / hard quantize: Off
- Auto-tune / pitch-snap devices: Off

## Track layout

| # | Name | Type | Role |
| --- | --- | --- | --- |
| 1 | Dry Centerfold | Audio | Hero vocal. Input: Ext. In 1 (or the interface mono channel). Monitor: In. Record arm on. |
| 2 | Drum Rack | MIDI | Receives live MIDI channel 10 from the bridge. |
| 3 | Melodic Synth | MIDI | Receives live MIDI channel 1, pitch bend ±12 st, CC11. |
| 4 | Kick Reinforce | Audio | Optional parallel kick, keyed from Drum Rack pad C1. Mixed under the dry vocal. |
| 5 | Sub Bed | Audio | Parallel sub, band-limited 30–90 Hz. Phase reference is the dry vocal. |
| 6 | Harmonic Bed | Audio | Quiet harmonic support. Never louder than Dry Centerfold. |
| R | Centerfold Bus | Return | Sum of reinforcement only. Dry Centerfold routes to Main, not through this return. |

## Inserts on Dry Centerfold

1. `SubCenterfold_Bridge` Max Audio Effect (built from `m4l/src/`).
2. Utility: Width 0 if the capture is mono.
3. No gate, compressor, or tuner in front of the bridge.

The bridge dry outlet is the track output. Envelope and gate are control signals only.

## MIDI / OSC routing

- Bridge MIDI out -> Drum Rack (ch 10) and Melodic Synth (ch 1)
- Drum map: kick 36, snare 38, inward_k 40, hat_closed 42, hat_open 46, lip_roll 39, click 37
- OSC UDP: `127.0.0.1:7400`
  - `/sf/onset time_sec strength peak`
  - `/sf/pitch time_sec f0_hz confidence voiced`
  - `/sf/session/done filename`
- `/sf/session/done` carries a filename such as `raw_dry.wav`, never a filesystem path.

## Gain staging

- Interface: manual mode, onboard DSP / HPF / limiter off
- Target dry peaks: −18 to −12 dBFS on hard kicks
- Dry Centerfold fader: 0 dB
- Kick Reinforce: start −8 dB
- Sub Bed: start −10 dB, high-pass 30 Hz, low-pass 90 Hz
- Harmonic Bed: start −14 dB

## What the template must not do

- Hard-quantize live MIDI or clip onsets
- Snap F0 / enable auto-tune by default
- Replace uncertain hits with guessed Drum Rack notes
- Print over `raw_dry.wav`
- Put a classifier, LLM, or offline worker inside the audio device

## Build `Centerfold_12.als`

1. Open Live 12 at 48 kHz.
2. Create the tracks, return, and sends in the table above.
3. Drop the built `SubCenterfold_Bridge.amxd` on Dry Centerfold.
4. Set MIDI From on Drum Rack and Melodic Synth to the bridge device.
5. Turn Record Quantization Off (Edit menu) and disable warp on new audio clips.
6. Save the set as `m4l/templates/Centerfold_12.als` from Live. Commit that file only after Live writes it.
