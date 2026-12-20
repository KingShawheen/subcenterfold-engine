"""CLI entrypoint for Centerfold Sub (`centerfold-audio`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from worker.capture.watch_folder import ingest_wav, inspect_wav, write_manifest
from worker.dsp.master_audit import audit_session
from worker.loop.critique_diff import propose_mix_patch
from worker.ml.dataset_builder import import_dataset
from worker.ml.train_classifier import train_classifier
from worker.paths import ensure_derived_dirs
from worker.process import process_session


def _later(milestone: str, feature: str, fn, *args) -> int:
    try:
        fn(*args)
    except NotImplementedError as exc:
        print(f"{feature} is reserved for {milestone}: {exc}")
        return 2
    return 0


def cmd_record_prep(args: argparse.Namespace) -> int:
    wav_path = Path(args.wav)
    session_dir = Path(args.session_dir)
    layout = ensure_derived_dirs(session_dir)
    manifest = ingest_wav(wav_path, session_dir=session_dir, session_id=args.session_id)
    write_manifest(manifest, layout["reports"])
    print("reports/session.json")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    manifest = inspect_wav(Path(args.wav), session_id=args.session_id)
    print(manifest)
    return 0


def cmd_dataset_import(args: argparse.Namespace) -> int:
    manifest = import_dataset(Path(args.source), Path(args.dest))
    print(manifest.name)
    return 0


def cmd_train(_args: argparse.Namespace) -> int:
    path = train_classifier()
    print(path.name)
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    result = process_session(Path(args.session_dir))
    print(result["midi"])
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    session_dir = Path(args.session_dir)

    def _audit() -> None:
        audit_session(session_dir)
        propose_mix_patch(session_dir)

    return _later("Milestone 4", "audit", _audit)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="subcenterfold")
    sub = parser.add_subparsers(dest="command", required=True)

    record = sub.add_parser("record-prep", help="Inspect a WAV and write session.json")
    record.add_argument("wav")
    record.add_argument("--session-dir", required=True)
    record.add_argument("--session-id", default="session")
    record.set_defaults(func=cmd_record_prep)

    inspect = sub.add_parser("inspect", help="Read-only WAV inspection")
    inspect.add_argument("wav")
    inspect.add_argument("--session-id", default="session")
    inspect.set_defaults(func=cmd_inspect)

    dataset = sub.add_parser("dataset", help="Dataset commands")
    dataset_sub = dataset.add_subparsers(dest="dataset_command", required=True)
    dataset_import = dataset_sub.add_parser("import")
    dataset_import.add_argument("source")
    dataset_import.add_argument("dest")
    dataset_import.set_defaults(func=cmd_dataset_import)

    train = sub.add_parser("train", help="Write local classifier calibration summary")
    train.set_defaults(func=cmd_train)

    process = sub.add_parser("process", help="Onset/F0, separation, gated multi-lane MIDI")
    process.add_argument("session_dir")
    process.set_defaults(func=cmd_process)

    audit = sub.add_parser("audit", help="Mix audit (Milestone 4)")
    audit.add_argument("session_dir")
    audit.set_defaults(func=cmd_audit)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
