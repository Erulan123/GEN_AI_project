"""reads the transcriptions of the 3 published systems that come with ISMIR2014 so 06 can score them"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
labels = common.load_script("04")

SYSTEMS = ["smstools", "melotranscript", "ryynanen"]
TEST_SET = "ismir2014_test"


def main() -> None:
    for system in SYSTEMS:
        out_dir = common.OUTPUTS / "published" / system / TEST_SET / "notes"
        out_dir.mkdir(parents=True, exist_ok=True)
        total = 0
        for row in common.read_split(TEST_SET):
            truth = common.PROJECT / row["labels"]
            path = truth.with_name(f"{row['id']}.{system}.not")
            notes = common.clean_notes(labels.read_ismir2014(path))
            labels.save_notes(notes, out_dir / f"{row['id']}.csv")
            total += len(notes)
        print(f"{system}: {total} notes -> {common.relative(out_dir)}")


if __name__ == "__main__":
    main()
