# Max for Live bridge (Milestone 3)

Live-lane sources (reviewable without Max):

- `src/transient_gate.gendsp` — gen~ GenExpr: dry hero, envelope follower, hysteresis gate, unquantized onset impulse
- `src/osc_midi_router.js` — Max `[js]` OSC/MIDI router for `/sf/onset`, `/sf/pitch`, `/sf/session/done`
- `src/BRIDGE_PATCH.md` — audio-effect graph and scheduler wiring
- `templates/Centerfold_12.md` — Live 12 track, MIDI, and OSC routing

## Real-time contract

- Gating, envelope following, and onset impulses run in gen~ inside the audio callback.
- OSC/MIDI routing runs in Max `[js]` on the scheduler thread, fed by a bounded queue.
- Zero AI and zero offline-worker code in the sub-10 ms callback.
- Dry audio is always `out1`. Reinforcement MIDI is optional and confidence-gated.
- Event times stay as performed. Hard quantization and auto-tune stay off.
- Hits below confidence `0.65` dry-passthrough and emit no MIDI.

## Host binaries

This tree does **not** contain `SubCenterfold_Bridge.amxd` or `templates/Centerfold_12.als`.
Those files must be saved by Max for Live and Ableton Live 12. Placeholder binaries are not committed.

### Build `SubCenterfold_Bridge.amxd`

1. Install Ableton Live 12 with Max for Live.
2. Create a Max Audio Effect.
3. Add `[plugin~]` / `[plugout~]` and a `[gen~]` whose codebox contains `src/transient_gate.gendsp`.
4. Add `[js osc_midi_router.js]` and point its search path at `m4l/src/`.
5. Wire the graph in `src/BRIDGE_PATCH.md` (`edge~`, `snapshot~`, `fzero~`, `udpsend`, `midiout`).
6. Freeze the device and save as `m4l/SubCenterfold_Bridge.amxd`.

### Build `Centerfold_12.als`

Follow `templates/Centerfold_12.md` and save the set from Live 12.

## Local smoke check (after the device exists)

1. Set Live to 48 kHz and a 128-sample buffer.
2. Speak or beatbox into Dry Centerfold. Confirm the dry path is audible and undelayed relative to the input monitor.
3. Confirm OSC `/sf/onset` times follow the performance instead of a 1/16 grid.
4. Confirm `/sf/session/done` prints a filename only.
