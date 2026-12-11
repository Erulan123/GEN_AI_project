# Overfit test: can we fine-tune YourMT3+ on our data?

Run on 16 Nov 2026 by Erulan. This is the go/no-go check before the real fine-tuning (proposal, risks table: "Before 17 Nov we check that we can overfit 20 clips").

**Answer: yes, fine-tuning works.** The official weights load into our training setup without any mismatch, training runs on our GPU, the loss falls, and the trained model is clearly better on the clips it was trained on.

## Setup
- **Start:** the official YourMT3+ checkpoint `YPTF.MoE+Multi (noPS)`, the same model as the baseline.
- **Data:** 20 CSD clips, English songs 1–10 in both keys (30.7 min of audio), converted by `scripts/07_prepare_training_data.py`.
- **Training:** `scripts/08_train.py --variant overfit`. This is a **full fine-tune**: all weights are trained.
  - 50 epochs of 200 random 2-second windows, so 2,500 steps of 4 windows each.
  - Learning rate 1e-4 (after a warm-up), bf16 mixed precision.
- **Evaluation:** the 20 clips transcribed with `05_transcribe.py --checkpoint csd_overfit@last.ckpt` and scored with `06_score.py`, the same way as the baseline.

**Changes to Jue's `OVERFIT_TEST.md`, and why:**

| Change | Why |
|---|---|
| Batch 2/4 instead of 4/8 | 4/8 fills all 16 GB of GPU memory, and each step then takes ~11 s instead of ~0.6 s. The instructions suggest 2/4 for this case. |
| No pitch-shift augmentation (`-ps 0 0`) | YourMT3+'s training default shifts pitches by up to ±2 semitones. The official noPS model was trained without it, and with it our first run got worse at pitch (see below). |
| No validation during training | YourMT3+ validates by transcribing every clip, which takes ~1 min per clip during training. We score with 05 and 06 afterwards instead. |
| Run from our script 08, not `train.py` | `train.py` crashes on a switched-off logger and doesn't work with data-loading workers on Windows. Script 08 calls the same YourMT3+ functions in the same order. |

## Results (the 20 training clips)

|  | COn F1 | **COnP F1** | COnPOff F1 | Training time | Peak GPU memory | Final loss |
|---|---|---|---|---|---|---|
| Official model (before) | 0.786 | **0.742** | 0.556 | | | |
| Run 1: with pitch shift | 0.854 | **0.649** | 0.558 | 22.4 min | 11.9 GB | 0.31 |
| **Run 2: without pitch shift** | **0.901** | **0.883** | **0.818** | 22.3 min | 11.7 GB | 0.23 |

**Error counts** (out of 3,091 reference notes):

|  | correct | start > 50 ms off | wrong pitch | merged | split | missed |
|---|---|---|---|---|---|---|
| Official model | 2166 | 522 | 114 | 133 | 87 | 90 |
| Run 1 | 1957 | 376 | **658** | 58 | 49 | 85 |
| Run 2 | **2660** | 280 | 51 | 38 | 16 | 53 |

## What we see
1. **The pipeline works.**
   - The official weights load with 0 missing and 0 unexpected parameters.
   - After training, every type of error is less frequent. Timing improves most: merged notes fall by 71% and late starts by 46%. These are exactly the baseline's weaknesses on CSD.
2. **Run 1 shows why the settings must be checked, not trusted.**
   - With YourMT3+'s default pitch shift, timing improved but pitch got much worse. Notes with the exact pitch fell from 94% to 77%, and the errors spread evenly over ±1 and ±2 semitones: the fingerprint of the random shift.
   - The noPS model was trained without pitch shift, so it must stay off for us.
3. **The model did not learn the clips perfectly.**
   - The loss levelled off at ~0.23, not near 0, and COnP reached 0.88, not ~1.
   - Possible reasons:
     - The run is short: the learning rate only reaches its full value at step 1,000 of 2,500.
     - Each step sees a random 2-second window, not whole clips.
     - The loss covers all 13 output channels of the decoder, not only singing.
   - That doesn't affect the go/no-go answer, but it matters when choosing the number of epochs and the learning rate for the real runs.
4. **This model is not a better transcriber.** It was trained to memorise 20 clips, so it isn't used on the test sets. The real fine-tuning (LoRA rank 4 and 16, full) trains on all training data and is scored on the 4 test sets.

## Files
```
overfit_test/
├── overfit_test_results.md         this file
├── train_log.csv                   run 2: training loss every 5 steps, learning rate
├── run_info.json                   run 2: settings, steps, time, peak GPU memory, checkpoint path
├── csd_train/                      run 2: MIDI, timing.csv, run_info.json, scores.csv of the 20 clips
├── first_run_with_pitch_shift/     run 1: train_log.csv, run_info.json, scores.csv
└── figures/                        made by notebooks/02_overfit_test.ipynb
```
The trained model itself was not in git (560 MB), and it no longer exists: on 29 Nov a 32-step quick check replaced it. Since then, 08 saves quick checks in their own folder. The results above, the MIDI files and the logs are kept; the model can be trained again with the commands below (22 min).

## How to reproduce
From the project folder, after scripts 01–04:
```bash
.venv/Scripts/python.exe scripts/07_prepare_training_data.py
.venv/Scripts/python.exe scripts/08_train.py --variant overfit
.venv/Scripts/python.exe scripts/05_transcribe.py --test-set csd_train --limit 20 --checkpoint csd_overfit@last.ckpt --run-name overfit_test
.venv/Scripts/python.exe scripts/06_score.py --test-set csd_train --run overfit_test
```
The "before" scores come from the same 05 and 06 commands without `--checkpoint` and `--run-name`. Training uses random windows, so a re-run gives similar but not identical numbers.
