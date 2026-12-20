# SubCenterfold Bridge patch wiring

This is the Max for Live audio-effect graph for `SubCenterfold_Bridge.amxd`.
Build the `.amxd` in Max for Live. Do not substitute a placeholder binary.

## Signal flow

```
Live audio in (dry vocal, mono)
        |
        v
   [plugin~] / [adc~]
        |
        +-----------------------------+
        |                             |
        v                             v
 [gen~ @gen transient_gate]     dry delay-compensated path
   out1 dry hero  -------------------+--> [plugout~]  (hero, always on)
   out2 envelope --> [snapshot~ 5]
   out3 onset    --> [edge~] --> bang
   out4 gate     --> [snapshot~ 5]
   out5 fast env --> [snapshot~ 5]
        |
        +--> [fzero~] pitch (native Max, not a model)
```

The gen~ codebox loads `m4l/src/transient_gate.gendsp`.
The `[js osc_midi_router.js]` object loads `m4l/src/osc_midi_router.js`.

## Scheduler / message flow (not the audio callback)

1. `edge~` fires on each gen~ onset impulse. Capture `timer` or `clocker` time in seconds. Do not snap to Live's grid.
2. Pack `onset <time_sec> <fast_env> <envelope>` into `[js]`.
3. Pack `pitch <time_sec> <f0_hz> <fzero_conf> <voiced>` from `[fzero~]`.
4. `[js]` outlet 0 -> OSC (`udpsend` to `127.0.0.1:7400`). Prefix lists with the address:
   - `/sf/onset time_sec strength peak`
   - `/sf/pitch time_sec f0_hz confidence voiced`
   - `/sf/session/done filename`
5. `[js]` outlet 1 -> `[midiformat]` / `[midiout]`.
6. Optional post-take `classify <time_sec> <label> <confidence> <peak> <f0_hz>` may arrive later. Confidence below `0.65` emits no MIDI.

`[js]` and UDP live on the Max scheduler. The audio callback is gen~ plus I/O only.

## Device parameters

| Live name | gen~ Param | Default |
| --- | --- | --- |
| Attack | `attack_ms` | 1.5 |
| Release | `release_ms` | 70 |
| Open | `open_thresh` | 0.06 |
| Close | `close_thresh` | 0.03 |
| Fast | `fast_ms` | 1.0 |
| Slow | `slow_ms` | 22 |
| Ratio | `onset_ratio` | 2.4 |
| Floor | `onset_floor` | 0.04 |

Leave Live warp, groove, and record quantization off on the dry track.

## OSC pack without CNMAT

If the CNMAT OSC package is not installed, send the `[js]` outlet-0 list through `[tosymbol]` / `[sprintf]` into `[udpsend]`, or install CNMAT and use `[o.pack /sf/onset]` etc. Addresses must stay `/sf/onset`, `/sf/pitch`, and `/sf/session/done`.
