"""measures how much time and memory go to the encoder and to the decoding loop"""

import argparse
import importlib
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
transcribe = common.load_script("05")


class Stopwatch:
    def __init__(self):
        self.seconds, self.calls, self.peak_mb = 0.0, 0, 0

    def wrap(self, function):
        def timed(*args, **kwargs):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = function(*args, **kwargs)
            torch.cuda.synchronize()
            self.seconds += time.perf_counter() - start
            self.calls += 1
            self.peak_mb = max(self.peak_mb, round(torch.cuda.max_memory_allocated() / 2**20))
            return result
        return timed


def profile(model, files, batch_size: int, singing_only: bool) -> dict:
    import model.ymt3 as ymt3

    transcribe.set_decoding(model, singing_only=singing_only)
    encoder, decoding = Stopwatch(), Stopwatch()
    original_forward, original_generate = model.encoder.forward, ymt3.task_cond_dec_generate
    transcribe.transcribe_file(model, files[0], batch_size)
    model.encoder.forward = encoder.wrap(original_forward)
    ymt3.task_cond_dec_generate = decoding.wrap(original_generate)
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        steps = []
        for path in files:
            steps += transcribe.transcribe_file(model, path, batch_size)[2]
        torch.cuda.synchronize()
        total = time.perf_counter() - start
    finally:
        model.encoder.forward, ymt3.task_cond_dec_generate = original_forward, original_generate
    return {
        "decoding": "singing only" if singing_only else "all 13 channels",
        "batch_size": batch_size,
        "batches": decoding.calls,
        "total_s": round(total, 2),
        "encoder_s": round(encoder.seconds, 2),
        "decoding_loop_s": round(decoding.seconds, 2),
        "other_s": round(total - encoder.seconds - decoding.seconds, 2),
        "decoder_steps": sum(steps),
        "ms_per_decoder_step": round(1000 * decoding.seconds / sum(steps), 2),
        "encoder_peak_MB": encoder.peak_mb,
        "decoding_peak_MB": decoding.peak_mb,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Time the encoder and the decoding loop separately.")
    parser.add_argument("--test-set", default="csd_test2")
    parser.add_argument("--checkpoint", default="g8_full@best.ckpt")
    parser.add_argument("--files", type=int, default=5)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 32, 64])
    args = parser.parse_args(argv)

    files = [path for _, path in transcribe.list_recordings(args.test_set, args.files)]
    model = transcribe.load_model("main", args.checkpoint)
    rows = []
    for batch_size in args.batch_sizes:
        for singing_only in (False, True):
            rows.append(profile(model, files, batch_size, singing_only))
            print(rows[-1])
    out = common.OUTPUTS / "decoding" / "profile.csv"
    common.write_csv(out, rows)
    print(f"Saved {common.relative(out)}")


if __name__ == "__main__":
    main()
