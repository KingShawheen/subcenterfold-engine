// SUBCENTERFOLD osc_midi_router.js
// Max [js] / [jsui] companion for the live bridge. Runs on the Max scheduler
// thread, never inside the sub-10 ms audio callback. gen~ owns gating and
// envelope following. This file only queues, routes OSC, and emits MIDI.
//
// OSC contracts: /sf/onset  /sf/pitch  /sf/session/done
// Micro-timing is preserved: event times are forwarded as received.
// Hard quantization and auto-tune stay off. Low-confidence hits emit no MIDI.
// Session-done payloads are filenames only.

autowatch = 1;
inlets = 1;
outlets = 3;
// outlet 0: OSC lists  (address, then args)
// outlet 1: MIDI lists (status, data1, data2) for [midiout]
// outlet 2: status / dry-fallback notices

var CONFIDENCE_THRESHOLD = 0.65;
var HARD_QUANTIZE = 0;
var AUTO_TUNE = 0;
var QUEUE_MAX = 256;
var DRUM_CHANNEL = 9;
var MELODIC_CHANNEL = 0;
var PITCH_BEND_RANGE_SEMITONES = 12.0;
var NOTE_OFF_MS = 40;

var DRUM_NOTES = {
    kick: 36,
    snare: 38,
    inward_k: 40,
    hat_closed: 42,
    hat_open: 46,
    lip_roll: 39,
    click: 37
};

var queue = [];
var lastOnsetTime = 0.0;
var lastPeak = 0.6;
var lastGate = 0;
var heldNote = null;
var heldChannel = 0;

function bang() {
    drain();
}

function reset() {
    queue = [];
    lastOnsetTime = 0.0;
    lastPeak = 0.6;
    lastGate = 0;
    releaseHeld();
}

function anything() {
    var args = arrayfromargs(arguments);
    args.unshift(messagename);
    routeMessage(args);
}

function list() {
    routeMessage(arrayfromargs(arguments));
}

function msg_float(v) {
    envelope(v);
}

function msg_int(v) {
    gate(v);
}

function onset() {
    var a = arrayfromargs(arguments);
    enqueue({
        kind: "onset",
        time_sec: num(a[0], 0.0),
        strength: num(a[1], 0.0),
        peak: num(a[2], 0.0)
    });
    drain();
}

function pitch() {
    var a = arrayfromargs(arguments);
    enqueue({
        kind: "pitch",
        time_sec: num(a[0], 0.0),
        f0_hz: num(a[1], 0.0),
        confidence: num(a[2], 0.0),
        voiced: num(a[3], 0) ? 1 : 0
    });
    drain();
}

function classify() {
    var a = arrayfromargs(arguments);
    enqueue({
        kind: "class",
        time_sec: num(a[0], lastOnsetTime),
        label: a[1] !== undefined ? String(a[1]) : "",
        confidence: num(a[2], 0.0),
        peak: num(a[3], lastPeak),
        f0_hz: a[4] !== undefined ? num(a[4], 0.0) : 0.0
    });
    drain();
}

function session_done() {
    var a = arrayfromargs(arguments);
    enqueue({
        kind: "session_done",
        filename: basenameOnly(a[0] !== undefined ? a[0] : "raw_dry.wav")
    });
    drain();
}

function gate(v) {
    lastGate = v ? 1 : 0;
    if (!lastGate) {
        releaseHeld();
    }
}

function envelope(v) {
    lastPeak = Math.max(lastPeak * 0.5, num(v, 0.0));
}

function routeMessage(args) {
    if (!args || !args.length) {
        return;
    }
    var head = String(args[0]);
    var rest = args.slice(1);
    if (head === "/sf/onset" || head === "onset") {
        onset.apply(this, rest);
        return;
    }
    if (head === "/sf/pitch" || head === "pitch") {
        pitch.apply(this, rest);
        return;
    }
    if (head === "/sf/session/done" || head === "session_done" || head === "session/done") {
        session_done.apply(this, rest);
        return;
    }
    if (head === "classify" || head === "class") {
        classify.apply(this, rest);
        return;
    }
    if (head === "gate") {
        gate(rest[0]);
        return;
    }
    if (head === "envelope" || head === "env") {
        envelope(rest[0]);
        return;
    }
    if (head === "reset") {
        reset();
        return;
    }
    outlet(2, "ignored", head);
}

function enqueue(evt) {
    if (queue.length >= QUEUE_MAX) {
        queue.shift();
        outlet(2, "queue_drop");
    }
    queue.push(evt);
}

function drain() {
    while (queue.length) {
        dispatch(queue.shift());
    }
}

function dispatch(evt) {
    if (HARD_QUANTIZE) {
        outlet(2, "error", "hard_quantize_must_stay_off");
        return;
    }
    if (evt.kind === "onset") {
        lastOnsetTime = evt.time_sec;
        lastPeak = evt.peak > 0 ? evt.peak : lastPeak;
        outlet(0, "/sf/onset", evt.time_sec, evt.strength, evt.peak);
        return;
    }
    if (evt.kind === "pitch") {
        outlet(0, "/sf/pitch", evt.time_sec, evt.f0_hz, evt.confidence, evt.voiced);
        if (evt.voiced && evt.confidence >= CONFIDENCE_THRESHOLD && evt.f0_hz > 0) {
            emitMelodic(evt.f0_hz, evt.peak || lastPeak, evt.confidence);
        }
        return;
    }
    if (evt.kind === "class") {
        handleClass(evt);
        return;
    }
    if (evt.kind === "session_done") {
        releaseHeld();
        outlet(0, "/sf/session/done", basenameOnly(evt.filename));
    }
}

function handleClass(evt) {
    if (evt.confidence < CONFIDENCE_THRESHOLD || !evt.label) {
        outlet(2, "dry_passthrough", evt.time_sec, evt.confidence);
        return;
    }
    if (DRUM_NOTES.hasOwnProperty(evt.label)) {
        emitDrum(DRUM_NOTES[evt.label], evt.peak);
        return;
    }
    if (evt.f0_hz > 0 && !AUTO_TUNE) {
        emitMelodic(evt.f0_hz, evt.peak, evt.confidence);
        return;
    }
    outlet(2, "dry_passthrough", evt.time_sec, evt.confidence);
}

function emitDrum(note, peak) {
    var vel = velocityFromPeak(peak);
    releaseHeld();
    midi3(0x90 | DRUM_CHANNEL, note, vel);
    midi3(0xB0 | DRUM_CHANNEL, 11, vel);
    heldNote = note;
    heldChannel = DRUM_CHANNEL;
    scheduleNoteOff();
}

function emitMelodic(f0_hz, peak, confidence) {
    var midiFloat = hzToMidi(f0_hz);
    var note = clamp(Math.round(midiFloat), 0, 127);
    var cents = (midiFloat - note) * 100.0;
    var vel = velocityFromPeak(peak);
    releaseHeld();
    midi3(0xB0 | MELODIC_CHANNEL, 101, 0);
    midi3(0xB0 | MELODIC_CHANNEL, 100, 0);
    midi3(0xB0 | MELODIC_CHANNEL, 6, PITCH_BEND_RANGE_SEMITONES);
    midi3(0xB0 | MELODIC_CHANNEL, 38, 0);
    pitchBend(MELODIC_CHANNEL, cents);
    midi3(0x90 | MELODIC_CHANNEL, note, vel);
    midi3(0xB0 | MELODIC_CHANNEL, 11, vel);
    heldNote = note;
    heldChannel = MELODIC_CHANNEL;
    outlet(2, "melodic", note, cents, confidence);
    scheduleNoteOff();
}

function scheduleNoteOff() {
    var task = new Task(releaseHeld, this);
    task.schedule(NOTE_OFF_MS);
}

function releaseHeld() {
    if (heldNote === null) {
        return;
    }
    midi3(0x80 | heldChannel, heldNote, 0);
    heldNote = null;
}

function midi3(status, data1, data2) {
    outlet(1, status, data1, data2);
}

function pitchBend(channel, cents) {
    var span = Math.max(PITCH_BEND_RANGE_SEMITONES, 1e-6) * 100.0;
    var value = 8192 + Math.round((cents / span) * 8191.0);
    value = clamp(value, 0, 16383);
    midi3(0xE0 | channel, value & 0x7F, (value >> 7) & 0x7F);
}

function velocityFromPeak(peak) {
    return clamp(Math.round(num(peak, 0.6) * 127.0), 1, 127);
}

function hzToMidi(hz) {
    return 69.0 + 12.0 * Math.log(hz / 440.0) / Math.LN2;
}

function basenameOnly(path) {
    var text = String(path || "raw_dry.wav").replace(/\\/g, "/");
    var parts = text.split("/");
    var name = parts[parts.length - 1];
    return name ? name : "raw_dry.wav";
}

function num(value, fallback) {
    var n = Number(value);
    return isFinite(n) ? n : fallback;
}

function clamp(value, lo, hi) {
    return Math.max(lo, Math.min(hi, value));
}
