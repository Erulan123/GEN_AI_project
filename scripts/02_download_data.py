"""downloads the datasets, checks them with md5 and unzips them"""

import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
RAW = common.RAW


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, path: Path, expected_md5: str) -> None:
    if path.exists() and md5(path) == expected_md5:
        print(f"  {path.name}: already downloaded")
        return
    print(f"  {path.name}: downloading...")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url) as response, open(partial, "wb") as file:
        shutil.copyfileobj(response, file, 2**20)
    partial.replace(path)
    if md5(path) != expected_md5:
        sys.exit(f"  {path.name}: md5 doesn't match. Delete the file and run again.")
    print(f"  {path.name}: md5 OK")


def zenodo_md5s(record: int) -> dict[str, str]:
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}") as response:
        files = json.load(response)["files"]
    return {file["key"]: file["checksum"].removeprefix("md5:") for file in files}


def zenodo_url(record: int, name: str) -> str:
    return f"https://zenodo.org/records/{record}/files/{name}?download=1"


def unzip(path: Path) -> None:
    print(f"  {path.name}: unzipping...")
    with zipfile.ZipFile(path) as archive:
        archive.extractall(path.parent)
    path.unlink()


def csd_counts() -> dict[str, int]:
    root = RAW / "csd" / "CSD"
    return {f"{language}/{kind}": len(list((root / language / kind).glob(f"*.{kind}")))
            for language in ("english", "korean") for kind in ("wav", "mid", "csv")}


def get_csd() -> str:
    if set(csd_counts().values()) != {100}:
        zip_path = RAW / "csd" / "CSD.zip"
        download(zenodo_url(4785016, "CSD.zip"), zip_path, "4c586caff29ca05264cf7223cad1b8a2")
        unzip(zip_path)

    counts = csd_counts()
    if set(counts.values()) != {100}:
        sys.exit(f"CSD is incomplete: {counts}")
    return "200 recordings, each with wav, mid and csv"


def n20emv2_songs() -> tuple[set[str], set[str]]:
    root = RAW / "n20emv2"
    folders = {path.parent.name for path in root.glob("data_sub*/*/vocals.wav")}
    annotations = root / "annotations.json"
    labelled = set(json.loads(annotations.read_text(encoding="utf-8"))) if annotations.exists() else set()
    return folders, labelled


def get_n20emv2() -> str:
    folders, labelled = n20emv2_songs()
    if not (len(folders) == 157 and folders == labelled):
        checksums = zenodo_md5s(10814703)
        for name in ["annotations.json"] + [f"data_sub{i}.zip" for i in range(1, 11)]:
            download(zenodo_url(10814703, name), RAW / "n20emv2" / name, checksums[name])
        for zip_path in sorted((RAW / "n20emv2").glob("data_sub*.zip")):
            unzip(zip_path)

    folders, labelled = n20emv2_songs()
    if not (len(folders) == 157 and folders == labelled):
        sys.exit(f"N20EMv2 is incomplete: {len(folders)} song folders, {len(labelled)} labelled songs")
    return "157 songs, all labelled in annotations.json"


def m4singer_clips() -> int:
    return len(list((RAW / "m4singer" / "m4singer").glob("*/*.wav")))


def get_m4singer() -> str:
    if m4singer_clips() != 20896:
        zip_path = RAW / "m4singer" / "m4singer.zip"
        if not zip_path.exists():
            return f"not found. Get m4singer.zip from Elise and put it in {zip_path.parent}"
        if md5(zip_path) != "ff0f2a87e56e3471eb79b00b23809f46":
            sys.exit("m4singer.zip: md5 doesn't match our copy.")
        unzip(zip_path)

    clips = m4singer_clips()
    if clips != 20896:
        sys.exit(f"M4Singer is incomplete: {clips} of 20896 clips")
    return "20896 clips"


def get_tonas() -> str:
    root = RAW / "tonas" / "TONAS"
    wavs = {path.stem for path in root.glob("*/*.wav") if not path.name.startswith("._")}
    notes = {path.name.removesuffix(".notes.Corrected") for path in root.glob("*/*.notes.Corrected")
             if not path.name.startswith("._")}
    if not wavs:
        return f"not found. Get the TONAS folder from the team and put it in {root.parent}"
    if not (len(wavs) == 72 and wavs == notes):
        sys.exit(f"TONAS is incomplete: {len(wavs)} wav files, {len(notes)} note files (72 of each expected)")
    return "72 recordings, each with its notes"


def opencpop_clips() -> int:
    return len(list((RAW / "opencpop" / "wavs").glob("*.wav")))


def get_opencpop() -> str:
    root = RAW / "opencpop"
    if opencpop_clips() != 3756:
        zip_path = root / "opencpop_segments.zip"
        if not zip_path.exists():
            return f"not found. Put opencpop_segments.zip (from the access email) in {root}"
        password = os.environ.get("OPENCPOP_PASSWORD")
        if not password:
            sys.exit("opencpop_segments.zip is encrypted: set OPENCPOP_PASSWORD (see the top of this script).")
        if md5(zip_path) != "dfe0714b9d2a1e3f2730c0bff2781229":
            sys.exit("opencpop_segments.zip: md5 doesn't match our copy.")
        print(f"  {zip_path.name}: unzipping...")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(root, pwd=password.encode())
        zip_path.unlink()

    clips = opencpop_clips()
    missing = [name for name in ("train.txt", "test.txt", "transcriptions.txt") if not (root / name).exists()]
    if clips != 3756 or missing:
        sys.exit(f"Opencpop is incomplete: {clips} of 3756 clips, missing {missing}")
    return "3756 clips from 100 songs, with their notes"


ISMIR2014_URL = "https://riuma.uma.es/rest/api/core/bitstreams/a141f08e-6486-400c-b70a-f34466986b2f/content"


def ismir2014_files() -> tuple[set[str], set[str]]:
    root = RAW / "ismir2014" / "ATIC_DataBase_Singing"
    wavs = {path.stem for path in (root / "Audios").glob("*.wav") if not path.name.startswith("._")}
    truth = {path.name.removesuffix(".GroundTruth.txt")
             for path in (root / "Groundtruth_And_SotaTranscriptions").glob("*.GroundTruth.txt")
             if not path.name.startswith("._")}
    return wavs, truth


def get_ismir2014() -> str:
    wavs, truth = ismir2014_files()
    if not (len(wavs) == 38 and wavs == truth):
        zip_path = RAW / "ismir2014" / "ATIC_DataBase_Singing.zip"
        download(ISMIR2014_URL, zip_path, "cd86aa5ebd0c43819a042d2ec7c74f40")
        unzip(zip_path)

    wavs, truth = ismir2014_files()
    if not (len(wavs) == 38 and wavs == truth):
        sys.exit(f"ISMIR2014 is incomplete: {len(wavs)} wav files, {len(truth)} ground-truth files (38 expected)")
    return "38 melodies, each with its ground truth and 3 published transcriptions"


DATASETS = {"csd": get_csd, "n20emv2": get_n20emv2, "m4singer": get_m4singer, "tonas": get_tonas,
            "opencpop": get_opencpop, "ismir2014": get_ismir2014}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and check the datasets.")
    parser.add_argument("--dataset", choices=list(DATASETS), help="only this dataset (default: all)")
    args = parser.parse_args()

    for name in [args.dataset] if args.dataset else DATASETS:
        print(f"{name}:")
        print(f"  {DATASETS[name]()}")


if __name__ == "__main__":
    main()
