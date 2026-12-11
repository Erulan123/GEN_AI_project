"""runs Basic Pitch on a test set as an outside baseline to compare with YourMT3+"""

import argparse
import importlib
import json
import platform
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import pretty_midi
import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Transcribe a test set with Basic Pitch.")
    parser.add_argument("--test-set", required=True, help="e.g. csd_test2, ismir2014_test")
    parser.add_argument("--run-name", default="basic_pitch", help="folder under outputs/ (default: basic_pitch)")
    parser.add_argument("--limit", type=int, help="only the first N recordings, for a quick test")
    args = parser.parse_args(argv)

    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model, predict

    out_dir = common.OUTPUTS / args.run_name / args.test_set
    midi_dir = out_dir / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)
    recordings = common.read_split(args.test_set)[:args.limit]
    print(f"{args.test_set}: {len(recordings)} recordings, Basic Pitch -> {common.relative(out_dir)}")

    model = Model(ICASSP_2022_MODEL_PATH)
    predict(str(common.PROJECT / recordings[0]["audio"]), model)

    rows = []
    for i, row in enumerate(recordings, start=1):
        audio_path = common.PROJECT / row["audio"]
        start = time.perf_counter()
        _, _, note_events = predict(str(audio_path), model)
        seconds = time.perf_counter() - start

        midi = pretty_midi.PrettyMIDI()
        voice = pretty_midi.Instrument(program=common.SINGING_PROGRAM)
        for onset, offset, pitch, amplitude, _ in note_events:
            voice.notes.append(pretty_midi.Note(int(round(127 * amplitude)), int(pitch), onset, offset))
        voice.notes.sort(key=lambda note: note.start)
        midi.instruments.append(voice)
        midi.write(str(midi_dir / f"{row['id']}.mid"))

        audio_seconds = soundfile.info(str(audio_path)).duration
        rows.append({"id": row["id"], "audio_seconds": round(audio_seconds, 2),
                     "transcribe_seconds": round(seconds, 3), "notes": len(note_events)})
        print(f"  [{i}/{len(recordings)}] {row['id']}: {audio_seconds:.1f} s audio, {seconds:.2f} s, "
              f"{len(note_events)} notes")

    common.write_csv(out_dir / "timing.csv", rows)
    total_audio = sum(row["audio_seconds"] for row in rows)
    total_time = sum(row["transcribe_seconds"] for row in rows)
    info = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "test_set": args.test_set,
        "recordings": len(rows),
        "model": f"Basic Pitch {version('basic-pitch')}",
        "settings": "defaults: onset 0.5, frame 0.3, min note 127.7 ms, melodia trick on",
        "device": "cpu",
        "cpu": platform.processor() or platform.machine(),
        "total_audio_minutes": round(total_audio / 60, 2),
        "total_transcribe_seconds": round(total_time, 1),
        "seconds_per_minute_of_audio": round(total_time / (total_audio / 60), 2),
        "timing_note": "per file: audio loading + model + notes; MIDI writing not included; one warm-up file",
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nDone: {info['total_audio_minutes']} min of audio in {info['total_transcribe_seconds']} s")


if __name__ == "__main__":
    main()
