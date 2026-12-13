"""decides for every recording if it is used for training, validation or testing"""

import importlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
RAW, SPLITS, relative = common.RAW, common.SPLITS, common.relative


def csd_rows() -> list[dict]:
    root = RAW / "csd" / "CSD"
    rows = []
    for language in ("english", "korean"):
        for wav in sorted((root / language / "wav").glob("*.wav")):
            song = int(wav.stem[2:5])
            if wav.stem.startswith("kr039"):
                split = "excluded"
            elif language == "korean":
                split = "test3"
            else:
                split = "train" if song <= 40 else "test2"
            rows.append({
                "id": wav.stem,
                "split": split,
                "audio": relative(wav),
                "labels": relative(root / language / "csv" / f"{wav.stem}.csv"),
                "language": language,
                "song": song,
                "key": wav.stem[-1],
            })
    return rows


def n20emv2_rows() -> list[dict]:
    root = RAW / "n20emv2"
    annotations = root / "annotations.json"
    if not annotations.exists():
        return []
    split_of = {song: entry["split"] for song, entry in
                json.loads(annotations.read_text(encoding="utf-8")).items()}

    rows = [{"id": wav.parent.name, "split": split_of[wav.parent.name],
             "audio": relative(wav), "labels": relative(annotations)}
            for wav in root.glob("data_sub*/*/vocals.wav")]
    return sorted(rows, key=lambda row: row["id"])


def tonas_rows() -> list[dict]:
    root = RAW / "tonas" / "TONAS"
    rows = [{"id": wav.stem, "split": "test", "audio": relative(wav),
             "labels": relative(wav.with_name(f"{wav.stem}.notes.Corrected")), "style": wav.parent.name}
            for wav in root.glob("*/*.wav") if not wav.name.startswith("._")]
    return sorted(rows, key=lambda row: row["id"])


def ismir2014_rows() -> list[dict]:
    root = RAW / "ismir2014" / "ATIC_DataBase_Singing"
    rows = [{"id": wav.stem, "split": "test", "audio": relative(wav),
             "labels": relative(root / "Groundtruth_And_SotaTranscriptions" / f"{wav.stem}.GroundTruth.txt"),
             "singer": wav.stem.rstrip("0123456789")}
            for wav in (root / "Audios").glob("*.wav") if not wav.name.startswith("._")]
    return sorted(rows, key=lambda row: row["id"])


def opencpop_rows() -> list[dict]:
    root = RAW / "opencpop"
    if not (root / "transcriptions.txt").exists():
        return []
    rows = []
    for split in ("train", "test"):
        for line in (root / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            clip = line.split("|")[0]
            rows.append({"id": clip, "split": split, "audio": relative(root / "wavs" / f"{clip}.wav"),
                         "labels": relative(root / "transcriptions.txt"), "song": int(clip[:4])})
    return sorted(rows, key=lambda row: row["id"])


DATASETS = {
    "csd": (csd_rows, {"train": 80, "test2": 20, "test3": 98, "excluded": 2}),
    "n20emv2": (n20emv2_rows, {"train": 123, "valid": 16, "test": 18}),
    "tonas": (tonas_rows, {"test": 72}),
    "opencpop": (opencpop_rows, {"train": 3550, "test": 206}),
    "ismir2014": (ismir2014_rows, {"test": 38}),
}


def main() -> None:
    SPLITS.mkdir(parents=True, exist_ok=True)
    wrong = []
    for name, (make_rows, expected) in DATASETS.items():
        rows = make_rows()
        if not rows:
            print(f"{name}: not found in data/raw/, skipped (run 02 first)")
            continue
        out = SPLITS / f"{name}.csv"
        common.write_csv(out, rows)

        counts = dict(Counter(row["split"] for row in rows))
        status = "OK" if counts == expected else f"EXPECTED {expected}"
        print(f"{relative(out)}: {counts}  {status}")
        if counts != expected:
            wrong.append(name)
    if wrong:
        sys.exit(f"Unexpected recording counts for: {', '.join(wrong)}. Check data/raw/ (02).")


if __name__ == "__main__":
    main()
