# Faster decoding for singing (H2, 9 Dec)

YourMT3+ writes notes for 13 instrument groups ("channels") at once. We only score singing, so 12 of the 13 are computed and thrown away. This file tests three changes to decoding, all options of `05_transcribe.py`. The defaults are unchanged, so every older result still reproduces. Figures: `notebooks/06_improvements.ipynb` (figures 22–25 in `outputs/final/figures/`).

| Option | What it does | Changed from YourMT3+ |
|---|---|---|
| `--singing-only` | decodes only channel 11 (programs 100/101, singing) | the decoder is shared across channels, so we give it only the singing channel's encoder output and tell it there is 1 channel |
| `--constrain` | on top of singing-only: the output layer may only write end, time shift, pitch 36–84 (C2–C6), velocity, tie and program 100 | a mask (−∞) on every other token, including program 101 ("choir") |
| `--skip-silence DB` | pieces of 2 s that are more than DB decibels quieter than the loudest piece of the file are not transcribed | audio pieces are dropped before the encoder |

## Setup
- **Model:** the full fine-tune (`g8_full@best.ckpt`) on `csd_test2` (20 songs, 27.5 min) for speed; all 5 models on all 6 test sets for quality.
- **Computer:** RTX 5080 (16 GB) and a 12-thread AMD CPU, Windows 11, torch 2.7.1. One run at a time, nothing else running.
- **Timing:** as in the earlier speed runs: audio loading + model + tokens to notes, one warm-up file first.
- **Checks before timing:** singing-only gives byte-identical MIDI to all channels on the CPU (3 csd_test2 songs, all options), and `scripts/tests/test_decoding.py` checks that one channel gives the same tokens as that channel in full decoding (channels 6 and 11, with and without the KV cache).

## Speed

Seconds per minute of audio (lower is faster), full fine-tune, `csd_test2`:

| Device and weights | Batch | All 13 channels | Singing only | KV cache, all → singing |
|---|---|---|---|---|
| GPU, 32-bit | 8 | 2.15 | 2.22 | 397 → 31 MB |
| GPU, 32-bit | 32 | **1.11** | 1.19 | 1.6 GB → 122 MB |
| GPU, 32-bit | 64 | 6.23 * | 6.19 * | 3.2 GB → 245 MB |
| GPU, 32-bit | 128 | 6.36 * | 7.41 * | 6.4 GB → 489 MB |
| GPU, bfloat16 | 64 | 1.26 | 1.00 | |
| GPU, bfloat16 | 128 | 1.26 | **0.93** | |
| CPU, 32-bit | 8 | 12.76 | **8.50** | |
| CPU, INT8 | 8 | 12.07 | 9.02 | |
| GPU, "fast": singing only + constrain + skip silence 40 dB, bfloat16 | 64 | | **0.89** | |

\* the GPU's memory is full and Windows spills into system RAM, which is slow (it does not raise "out of memory"). Peak GPU memory is the same with all channels and singing only (1.5 GB at batch 8, 10.8 GB at batch 64, 32-bit), so the KV cache is not what fills it. bfloat16 halves the memory, so batches of 64 and 128 fit.

The official setting (GPU, 32-bit, batch 8, all channels) takes 2.15 s; "fast" takes 0.89 s, **2.4× faster**, with the same quality (COnP 0.791 vs 0.787).

## Where the time goes

`tools/profile_decoding.py` times the encoder and the decoding loop separately (first 5 songs of `csd_test2`, GPU, 32-bit):

| Decoding | Batch | Encoder | Decoding loop | Other | Time per decoding step | Peak memory, encoder | Peak memory, decoding |
|---|---|---|---|---|---|---|---|
| all 13 channels | 8 | 3.32 s | 4.79 s | 0.72 s | 9.1 ms | 759 MB | 767 MB |
| singing only | 8 | 3.34 s | 4.80 s | 0.67 s | 9.1 ms | 759 MB | 308 MB |
| all 13 channels | 32 | 2.63 s | 1.98 s | 0.72 s | 9.5 ms | 2453 MB | 2288 MB |
| singing only | 32 | 2.74 s | 2.03 s | 0.67 s | 9.7 ms | 2453 MB | 642 MB |
| all 13 channels | 64 | 2.52 s | 1.65 s | 3.67 s | 10.0 ms | 3159 MB | 2715 MB |
| singing only | 64 | 2.58 s | 1.87 s | 3.41 s | 11.3 ms | 3159 MB | 766 MB |

A decoding step takes about 9–10 ms whether it computes 8 rows or 104 (8 × 13), so at these sizes the step is limited by launching the ~100 small GPU operations of the decoder, not by the arithmetic. Singing-only cuts the decoding memory by 2.5–3.5×, but the encoder needs as much or more, so the peak does not drop. ("Other" at batch 64 is the memory spill.)

## Quality

COnP F1 of the full fine-tune with 95% confidence intervals (`outputs/final/statistics.csv`; GPU, 32-bit, batch 8):

| Test set | All 13 channels | Singing only | Singing only + constrain |
|---|---|---|---|
| 1. n20emv2_test | 0.809 [0.784, 0.833] | 0.809 | 0.809 |
| 2. csd_test2 | 0.787 [0.745, 0.829] | 0.788 | 0.788 |
| 3. csd_test3 | 0.796 [0.773, 0.818] | 0.796 | 0.796 |
| 4. tonas_test | 0.325 [0.294, 0.357] | 0.325 | 0.325 |
| opencpop_test | 0.699 [0.669, 0.727] | 0.699 | 0.699 |
| ismir2014_test | 0.780 [0.757, 0.804] | 0.780 | 0.780 |

Over all 5 models × 6 test sets (30 pairs), singing-only differs from all channels by at most 0.0006 COnP, and `--constrain` differs from singing-only by exactly 0. No paired test is significant (`outputs/final/comparisons.csv`).

## What we see
- **On the GPU, singing-only only helps with large batches.** At batch 8 and 32 (32-bit) it is not faster: a decoding step takes about 9 ms whether it has 8 or 104 rows, because launching the step, not the arithmetic, sets its speed. At batch 64 and 128 (bfloat16) the all-channel decoder has 832–1664 rows per step, the arithmetic starts to count, and singing-only is **1.26–1.35× faster** (1.26 → 1.00 and 0.93 s). The KV cache shrinks 13×, but it was never the memory limit: the encoder sets the peak.
- **On the CPU it is a real gain: 1.5× faster** (12.8 → 8.5 s per minute of audio). There the arithmetic does set the speed, so 13× fewer decoder rows shows (not 13×, because the encoder still runs once per piece). INT8 is slightly slower on top of it (9.0 s).
- **Quality is unchanged.** Singing-only scores equal the all-channel scores within 0.0006 COnP on the GPU (different batch shapes round slightly differently), and the MIDI files were byte-identical in the CPU check (3 songs).
- **`--constrain` changes nothing**, and we can say why: `tools/count_programs.py` finds 0 of 137,270 notes written as program 101 in all 26 earlier runs, and only 0.81% on other instruments. The model already writes singing as program 100, so the mask has nothing to fix. We keep it as a guard (every token it writes is valid by construction) and report it as a negative result.
- **What made "fast" fast** is mostly bfloat16 and the larger batch, then singing-only: official 2.15 s → bfloat16 at batch 64 with all channels 1.26 s (1.7×) → singing only 1.00 s (1.26×) → constrain + skip silence 0.89 s (1.12×).
- **Skipping silence** (40 dB) dropped 80 of the 818 pieces of `csd_test2` (10%) and cost almost nothing: COnP 0.7905 vs 0.7911 for the same setting without it, 1 more missed note (57 vs 56 of 2,863).

## Files
- `outputs/decoding/<model>_<setting>/<test set>/`: `scores.csv`, `timing.csv`, `run_info.json` (with a `decoding` entry) and the MIDI files.
- `outputs/decoding/profile.csv`: time in the encoder vs the decoding loop (`tools/profile_decoding.py`).
- `outputs/final/statistics.csv`, `outputs/final/comparisons.csv`: confidence intervals and paired tests (`scripts/11_statistics.py`).

## How to reproduce
```
.venv/Scripts/python.exe tools/run_experiments.py --group decoding_speed
.venv/Scripts/python.exe tools/run_experiments.py --group decoding_quality
.venv/Scripts/python.exe tools/profile_decoding.py
.venv/Scripts/python.exe tools/count_programs.py
```
One run by hand, e.g. the "fast" setting:
```
.venv/Scripts/python.exe scripts/05_transcribe.py --test-set csd_test2 --checkpoint g8_full@best.ckpt --run-name decoding/full_fast --precision bf16 --batch-size 64 --singing-only --constrain --skip-silence 40
.venv/Scripts/python.exe scripts/06_score.py --test-set csd_test2 --run decoding/full_fast
```
