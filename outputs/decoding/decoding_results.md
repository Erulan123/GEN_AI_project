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
- **Timing:** as in the earlier speed runs: audio loading + model + tokens to notes, one warm-up file first. GPU times change by up to 30% between runs, so the settings we compare were timed again on 11 Dec in 3 rounds, taking turns (`repeated_timings.csv`).
- **Checks before timing:** on the CPU (32-bit), singing-only writes the same singing notes as all channels: all 2,763 notes of the 20 csd_test2 songs, and 19 of the 20 MIDI files are byte-identical (the other differs only outside the singing). Also, `scripts/tests/test_decoding.py` checks that one channel gives the same tokens as that channel in full decoding (channels 6 and 11, with and without the KV cache).

## Speed

Seconds per minute of audio (lower is faster), full fine-tune, `csd_test2`.

**GPU, 3 rounds on 11 Dec** (mean, and each round):

| Setting | All 13 channels | Singing only |
|---|---|---|
| 32-bit, batch 8 (official) | 2.01 (1.95, 1.88, 2.19) | |
| bfloat16, batch 32 | 1.05 (1.03, 1.03, 1.10) | 1.03 (1.01, 1.02, 1.05) |
| bfloat16, batch 64 | 1.00 (1.17, 0.91, 0.93) | 0.98 (1.11, 0.94, 0.90) |
| bfloat16, batch 128 | 1.01 (1.02, 1.00, 1.01) | 1.02 (1.02, 1.05, 0.99) |
| "fast": singing only + constrain + skip silence 40 dB, bfloat16, batch 64 | | **0.79** (0.78, 0.82, 0.77) |

**CPU, batch 8** (single runs; 32-bit was run on 9 and 11 Dec):

| Weights | All 13 channels | Singing only |
|---|---|---|
| 32-bit | 12.76 / 11.05 | **8.50 / 8.41** |
| INT8 | 12.07 | 9.02 |

**GPU, 32-bit** (single runs of 9 Dec):

| Batch | All 13 channels | Singing only | KV cache, all → singing |
|---|---|---|---|
| 8 | 2.15 | 2.22 | 397 → 31 MB |
| 32 | 1.11 | 1.19 | 1.6 GB → 122 MB |
| 64 | 6.23 * | 6.19 * | 3.2 GB → 245 MB |
| 128 | 6.36 * | 7.41 * | 6.4 GB → 489 MB |

\* the GPU's memory is full and Windows spills into system RAM, which is slow (it does not raise "out of memory"). Peak GPU memory is the same with all channels and singing only (1.5 GB at batch 8, 10.8 GB at batch 64, 32-bit), so the KV cache is not what fills it. bfloat16 halves the memory, so batches of 64 and 128 fit.

**Correction (11 Dec):** we first reported that singing-only is 1.26–1.35× faster on the GPU at batch 64 and 128 (1.26 → 1.00 and 0.93 s). Those were single runs made 2.5 hours apart. Timed in turns, the difference is gone. The 9 Dec runs stay in their folders.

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

A decoding step takes about 9–11 ms whether it computes 8 rows or 832 (64 × 13). Most likely the step is limited by launching the decoder's many small GPU operations, not by the arithmetic. Singing-only cuts the decoding memory by 2.5–3.5×, but the encoder needs as much or more, so the peak does not drop. ("Other" at batch 64 is the memory spill.)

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
- **On the GPU, singing-only does not help.** With bfloat16 it takes as long as all 13 channels at batch 32, 64 and 128 (differences of 0.02 s or less, smaller than between two runs of the same setting). This fits the profile above: a step takes as long with 13× fewer rows. The KV cache shrinks 13×, but it was never the memory limit: the encoder sets the peak.
- **On the CPU it is a real gain: 1.3–1.5× faster** (11.05 → 8.41 s on 11 Dec, 12.76 → 8.50 s on 9 Dec). Not 13×, because the encoder still runs once per piece. INT8 does not help on top of it (9.0 s).
- **Quality is unchanged.** Singing-only scores equal the all-channel scores within 0.0006 COnP on the GPU (different batch shapes round slightly differently), and on the CPU (32-bit) the singing notes are identical. With INT8 they are not: about a third of the notes shift slightly (895 of 2,746), most likely because INT8 picks its scale from the whole batch. The score does not drop (COnP 0.779 → 0.787).
- **`--constrain` changes nothing**, and we can say why: `tools/count_programs.py` finds 0 of 137,270 notes written as program 101 in all 26 earlier runs, and only 0.81% on other instruments. The model already writes singing as program 100, so the mask has nothing to fix. We keep it as a guard (every token it writes is valid by construction) and report it as a negative result.
- **What made "fast" fast** is mostly bfloat16 and the larger batch: 2.01 s for the official setting → 1.05 s with bfloat16 at batch 32 (1.9×) → 0.79 s (another 1.3×). Singing-only gives nothing here, so that last step probably comes from skipping silence; we did not time it on its own. In total 2.5×, with the same quality (COnP 0.791 vs 0.787).
- **Skipping silence** (40 dB) dropped 80 of the 818 pieces of `csd_test2` (10%) and cost almost nothing: COnP 0.7905 vs 0.7911 for the same setting without it, 1 more missed note (57 vs 56 of 2,863).

## Files
- `outputs/decoding/<model>_<setting>/<test set>/`: `scores.csv`, `timing.csv`, `run_info.json` (with a `decoding` entry) and the MIDI files.
- `outputs/decoding/repeated_timings.csv`: the 26 timings of 11 Dec, in the order they ran.
- `outputs/decoding/profile.csv`: time in the encoder vs the decoding loop (`tools/profile_decoding.py`).
- `outputs/final/statistics.csv`, `outputs/final/comparisons.csv`: confidence intervals and paired tests (`scripts/11_statistics.py`).

## How to reproduce
```
.venv/Scripts/python.exe tools/run_experiments.py --group decoding_speed
.venv/Scripts/python.exe tools/run_experiments.py --group decoding_quality
.venv/Scripts/python.exe tools/profile_decoding.py
.venv/Scripts/python.exe tools/count_programs.py
```
To compare speeds, repeat the runs and let the settings take turns: single runs are not precise enough. One run by hand, e.g. the "fast" setting:
```
.venv/Scripts/python.exe scripts/05_transcribe.py --test-set csd_test2 --checkpoint g8_full@best.ckpt --run-name decoding/full_fast --precision bf16 --batch-size 64 --singing-only --constrain --skip-silence 40
.venv/Scripts/python.exe scripts/06_score.py --test-set csd_test2 --run decoding/full_fast
```
