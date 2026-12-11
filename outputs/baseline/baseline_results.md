# Baseline: YourMT3+ as released

Run on 15 Nov 2026 by Erulan; test set 4, the small model and the speed settings added on 29 Nov 2026. This is the first row of our results matrix ("Baseline: YourMT3+ as released"), plus the first H2 measurements.

## Setup
- **Model:** YourMT3+ `YPTF.MoE+Multi (noPS)`, unchanged, with the same settings as the official demo: 32-bit weights, batch size 8.
- **Hardware:** RTX 5080 (16 GB), PyTorch 2.7.1 (CUDA 12.8).
- **Test sets:** from `data/splits/` (made by `scripts/03_make_splits.py`).
  - `n20emv2_test`: test set 1, the N20EMv2 official test split. 18 songs by singers not in training, 68.7 min of audio.
  - `csd_test2`: test set 2, CSD English songs 41–50 in both keys. 20 recordings, 27.5 min.
  - `csd_test3`: test set 3, CSD Korean songs 1–50 in both keys, **without song 39** (see below). 98 recordings, 147.7 min.
  - `tonas_test`: test set 4, TONAS. 72 a cappella flamenco recordings (Deblas and Martinetes) by many singers, 20.6 min. A style and singers the model has never heard.
  - `csd_train` (first 20 recordings only): not a test set. It holds the 20 training clips of the overfit test,
    transcribed by the official model as the "before" result (COnP 0.742). See `outputs/overfit_test/`.
- **Scoring:** `scripts/06_score.py` (mir_eval, 50 ms onset tolerance). F1 is averaged over recordings.

## Results

| Test set | COn F1 | **COnP F1** (main) | COnPOff F1 | Time per min of audio | Peak GPU memory |
|---|---|---|---|---|---|
| 1. n20emv2_test (amateur singers) | 0.873 | **0.722** | 0.428 | 1.83 s | 1531 MB |
| 2. csd_test2 (English) | 0.768 | **0.734** | 0.468 | 2.16 s | 1521 MB |
| 3. csd_test3 (Korean) | 0.850 | **0.826** | 0.664 | 2.14 s | 1811 MB |
| 4. tonas_test (flamenco) | 0.503 | **0.292** | 0.161 | 2.86 s | 1515 MB |

The model runs about 21–33× faster than real time. The test 3 timing includes song 39: it was measured before the song was excluded.

**Error types** (share of reference notes):

| Test set | correct | onset > 50 ms off | merged | wrong pitch | split | missed | octave |
|---|---|---|---|---|---|---|---|
| N20EMv2 | 69.7% | 5.6% | 6.3% | **12.4%** | 4.2% | 2.5% | 0 |
| CSD English | 68.4% | **18.7%** | 6.3% | 2.9% | 2.5% | 2.0% | 0 |
| CSD Korean | 76.4% | **12.6%** | 6.5% | 2.0% | 0.6% | 2.2% | 0 |
| TONAS | 17.3% | 9.9% | **45.6%** | 13.0% | 4.2% | 13.8% | 0 |

## What we see
1. **The main error depends on the dataset.**
   - On CSD, the main problem is timing: note starts more than 50 ms off are the most common error.
   - On N20EMv2 the timing is good (COn 0.873), but 12% of the notes have the wrong pitch.
   - A possible reason is that amateur singers drift off-pitch, while the labels follow the intended melody. To be checked by listening to a few cases.
   - For H1, this means fine-tuning should fix timing on CSD and pitch on N20EMv2.
2. **Korean scores higher than English**, although the model has heard neither. We expected the opposite. One possible reason is that the Korean songs are longer and slower; to be checked.
3. **kr039a and kr039b have a label error in CSD, so song 39 is excluded from test 3.**
   - All their labels are 0.25 s late, so they scored 0.08–0.10.
   - `06_score.py` flags this automatically: its column `best_shift_s` showed +0.25 s for both. Every other recording is within ±0.05 s.
   - `03_make_splits.py` puts song 39 in a split called `excluded`. With it, test 3 had COnP 0.811.
4. **1–2% of the predicted notes are labelled as other instruments** (piano, guitar, violin…), although the input is voice only (3.8% on TONAS). Scoring keeps only the singing track, so these notes are ignored. That's worth one sentence in the report.
5. **TONAS is far harder: COnP 0.29.**
   - Almost half of the reference notes are **merged**: the model writes one long note where the labels have several. Flamenco is full of ornaments, and the TONAS labels write them as separate short notes. The median TONAS note lasts 0.22 s, against 0.35 s in CSD English.
   - The model also misses 14% of the notes, and for one recording (`50-M1_JuanTalega`) it writes no notes at all.
   - The TONAS authors say the boundary between an ornament and a pitch glide is partly a matter of taste. So part of this gap is the labelling style, not only model errors.
   - **Tuning:** TONAS pitches include the singer's tuning (e.g. 66.43). `04_prepare_labels.py` removes it (66.43 → 66). It doesn't change the scores, because every singer's tuning is within ±50 cents, the pitch tolerance, but it keeps the error counts correct.
   - Labels to check: `57-M1_PacoelLobo` lines up best with a +0.21 s shift (COnP 0.08), like kr039. Not excluded yet.

## Extra check: Opencpop (Mandarin pop)

`opencpop_test`: the 5 official test songs of Opencpop, cut into 206 clips (16.1 min), one professional singer. Not one of our 4 test sets.

| Test set | COn F1 | **COnP F1** | COnPOff F1 | Time per min of audio | Peak GPU memory |
|---|---|---|---|---|---|
| opencpop_test | 0.752 | **0.691** | 0.447 | 6.67 s | 851 MB |

- **Pitch is almost always right** (1.5% wrong pitch). The errors are timing: 16% of note starts are more than 50 ms off, and 10% of notes are merged.
- **Where a note starts matters a lot here.** Opencpop lists every phoneme, so a note could start at its consonant or at its vowel. `04_prepare_labels.py` starts it at the vowel, like our other datasets, because a consonant has no pitch. With the consonant as the start, COnP would be 0.43, and 69 clips instead of 14 would look out of sync.
- 14 clips still line up best with a shift of 0.1–0.3 s (06's timing check). To check by listening.
- **Speed:** 6.67 s per minute of audio, about 3× slower than on the other test sets. The clips are short (5 s on average), and each file has a fixed cost.

## Small model (YPTF+Single noPS), for H2

Same test sets and settings, run `baseline_small`:

| Test set | COnP F1 main | **COnP F1 small** | Time per min, main → small | Peak GPU memory, main → small |
|---|---|---|---|---|
| 1. n20emv2_test | 0.722 | **0.739** | 1.83 → 1.29 s | 1531 → 1467 MB |
| 2. csd_test2 | 0.734 | **0.737** | 2.16 → 1.62 s | 1521 → 1457 MB |
| 3. csd_test3 | 0.826 | **0.811** | 2.14 → 1.61 s | 1811 → 1460 MB |
| 4. tonas_test | 0.292 | **0.238** | 2.86 → 1.82 s | 1515 → 1450 MB |

- The small model is about 25–35% faster, and it is **as good as the main model on tests 1–3** (within ±0.02 COnP; even slightly better on N20EMv2).
- On TONAS it is clearly worse (0.24): it merges and misses even more notes.
- The GPU memory is almost the same, so most of the memory is not used by the weights.

## Speed settings of the main model, for H2

The main model with 16-bit weights (`05_transcribe.py --precision`) and other batch sizes (`--batch-size`). The scores are the COnP F1; the time is per minute of audio.

| Setting | Test 1 | Test 2 | Test 3 | Test 4 | Time per min | Peak GPU memory |
|---|---|---|---|---|---|---|
| **Baseline:** 32-bit, batch 8 | 0.722 | 0.734 | 0.826 | 0.292 | 1.8–2.9 s | 1.5–1.8 GB |
| bfloat16, batch 8 | 0.720 | 0.730 | 0.825 | 0.296 | 2.1–3.0 s | **1.0 GB** |
| float16, batch 8 | 0 | 0 | 0 | 0 | 2.7–4.8 s | 1.0 GB |
| 32-bit, batch 1 | 0.722 | 0.734 | 0.825 | 0.292 | 7.3–8.8 s | 0.4 GB |
| 32-bit, batch 32 | 0.721 | 0.733 | 0.825 | 0.292 | **1.0–2.3 s** | 3.0–6.2 GB |

1. **The batch size changes the speed, not the notes.**
   - Batch 32 is about twice as fast as batch 8 (0.96 vs 1.83 s per minute on test 1), and uses about 3.5× more memory.
   - Batch 1 is about 4× slower.
   - Scores change by at most 0.001, only from rounding in the GPU calculations.
2. **bfloat16 saves a third of the memory and keeps the scores** (within 0.004). But it is **not faster**: about 9% slower than a 32-bit re-run on the same day (2.08 vs 1.91 s on test 1, 2.46 vs 2.26 s on test 2). The model writes its notes one token at a time, and at this batch size the time goes into many small steps, not into calculations that 16 bits could speed up.
3. **float16 breaks the model: it writes almost no notes**, e.g. 10 instead of 67 on `en041a`. No value overflows to infinity, so the model probably loses too much precision somewhere in float16 (its range is much smaller than bfloat16's). The proposal planned FP16; **bfloat16 is the 16-bit variant that works**, and it is the one to use for the H2 comparison. The fp16 option stays in 05 only so this can be reproduced.
4. **Caveat:** the baseline timings were measured on 15 Nov, the others on 29 Nov, on the same computer. A 32-bit re-run on 29 Nov was 4–5% slower than on 15 Nov (1.91 vs 1.83 s on test 1), so small timing differences don't mean much.

## Files
```
baseline/
├── figures/           PNG figures for slides: 1-5 by notebooks/01_baseline.ipynb, 6-9 by 03_after_midterm.ipynb
├── n20emv2_test/      18 MIDI files
├── csd_test2/         20 MIDI files (en041a.mid …)
├── csd_test3/         100 MIDI files (kr001a.mid …); kr039a/b are not scored
├── tonas_test/        72 MIDI files
└── csd_train/         20 MIDI files: the overfit test's clips, before training
    each test-set folder has:
    ├── midi/          one file per recording, singing = program 65
    ├── timing.csv     per recording: audio length, time taken, notes, instruments (program:count)
    ├── run_info.json  settings and totals of the run
    └── scores.csv     per recording: P/R/F1 for COn, COnP, COnPOff, error counts,
                       best_shift_s; last row = average
```
The other runs have the same 4 test-set folders: `outputs/baseline_small/`, `outputs/bf16/`, `outputs/fp16/`, `outputs/batch1/` and `outputs/batch32/`.

## How to reproduce
From the project folder, after running scripts 01–04:
```bash
for t in n20emv2_test csd_test2 csd_test3 tonas_test; do
  .venv/Scripts/python.exe scripts/05_transcribe.py --test-set $t
  .venv/Scripts/python.exe scripts/06_score.py --test-set $t
done
```
For the other runs, add the options to 05 and the run name to 06:

| Run | 05 options | 06 options |
|---|---|---|
| `baseline_small` | `--model small` | `--run baseline_small` |
| `bf16` | `--precision bf16 --run-name bf16` | `--run bf16` |
| `fp16` | `--precision fp16 --run-name fp16` | `--run fp16` |
| `batch1` | `--batch-size 1 --run-name batch1` | `--run batch1` |
| `batch32` | `--batch-size 32 --run-name batch32` | `--run batch32` |

The two CSD runs of the baseline were made with `transcribe.py`, the earlier version of `05_transcribe.py`. That's why their `run_info.json` is worded slightly differently. `05` gives the same MIDI files.

Timings differ slightly between runs. The model always picks its most likely token (greedy decoding), so the MIDI files and scores are identical. We checked this by re-running two files and comparing them byte by byte.
