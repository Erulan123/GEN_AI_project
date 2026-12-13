# Fine-tuning results (H1) and speed settings on the fine-tuned models (H2)

Trained on 3–4 Dec 2026 and tested on 4 Dec by Erulan; speed settings run on 7 Dec. The decoder-only fine-tune was added on 9 Dec, after the midterm feedback (focus on the decoder). The Gaussian time loss (decoder-only with Jue's loss) was trained on 12 Dec by Erulan and tested on all 6 test sets the same day (see the last section). These are the fine-tuning rows of our results matrix. Figures: `notebooks/04_fine_tuning.ipynb` (PNG files in `figures/`).

## Setup
- **Start:** the official YourMT3+ `YPTF.MoE+Multi (noPS)` checkpoint, the same for all four variants.
- **Training set:** CSD English songs 1–40 plus N20EMv2 train, 203 recordings, 8.3 h (`07_prepare_training_data.py`).
- **Training:** `08_train.py`, 10,000 steps, YourMT3+'s batch setting `-bsz 2 4`, no pitch-shift augmentation.
  - LoRA: on the 124 attention layers, AdamW with lr 2e-4, merged into the weights after training.
  - Decoder only: the encoder side (spectrogram, pre-encoder, encoder, 20.6M weights, BatchNorm included) is frozen; the decoder side (decoder, its input projection, token embeddings, output layer) is trained. Same optimizer and lr as the full fine-tune.
  - Full fine-tune: YourMT3+'s default optimizer (AdamWScale), lr 1e-4.
- **Checkpoint choice:** every 2,000 steps a checkpoint is scored on N20EMv2 valid (16 songs, never a test set). The one with the best COnP becomes `best.ckpt`, and it is the one tested.
- **Testing:** the same scripts and settings as the baseline (05 and 06, 32-bit weights, batch 8).

## Training

| Variant | Trained parameters | Training time | Peak GPU memory | Best checkpoint | COnP on valid |
|---|---|---|---|---|---|
| LoRA rank 4 | 290,816 (0.6%) | 71 min | 8.7 GB | step 8,000 | 0.722 |
| LoRA rank 16 | 1,163,264 (2.4%) | 71 min | 8.8 GB | step 6,000 | 0.726 |
| Decoder only | 25,920,000 (55%) | 56 min | 7.6 GB | step 6,000 | 0.712 |
| Decoder only + Gaussian time loss | 25,920,000 (55%) | 51 min | 7.6 GB | step 6,000 | 0.710 |
| Full fine-tune | 46,548,608 | 91 min | 11.7 GB | step 8,000 | 0.735 |

The Gaussian-loss row is from Erulan's run (`decoder_gauss/run_info.json`, `train_log.csv`); rescoring that `best.ckpt` on valid on another GPU gives COnP 0.711 (`outputs/decoder_gauss/valid/best/`).

All four reach their best validation score between step 6,000 and 8,000 and then stay flat or drop slightly, so 10,000 steps was enough. The baseline was not scored on the validation set.

## Results on the 4 test sets

**COnP F1** (start within 50 ms and right pitch), with the change from the baseline:

| Test set | Baseline | LoRA rank 4 | LoRA rank 16 | Decoder only | Full fine-tune |
|---|---|---|---|---|---|
| 1. n20emv2_test (amateur singers) | 0.722 | 0.789 (+0.07) | 0.791 (+0.07) | 0.780 (+0.06) | **0.809 (+0.09)** |
| 2. csd_test2 (English) | 0.734 | 0.777 (+0.04) | 0.777 (+0.04) | 0.762 (+0.03) | **0.787 (+0.05)** |
| 3. csd_test3 (Korean) | 0.826 | 0.808 (−0.02) | 0.797 (−0.03) | **0.830 (0.00)** | 0.796 (−0.03) |
| 4. tonas_test (flamenco) | 0.292 | 0.282 (−0.01) | 0.294 (0.00) | 0.307 (+0.01) | **0.325 (+0.03)** |
| opencpop_test (extra check) | 0.691 | **0.722 (+0.03)** | 0.696 (0.00) | 0.719 (+0.03) | 0.699 (+0.01) |

**COnPOff F1** (COnP, plus the note ends at the right time):

| Test set | Baseline | LoRA rank 4 | LoRA rank 16 | Decoder only | Full fine-tune |
|---|---|---|---|---|---|
| 1. n20emv2_test | 0.428 | 0.725 | 0.728 | 0.701 | **0.749** |
| 2. csd_test2 | 0.468 | 0.626 | 0.636 | 0.584 | **0.645** |
| 3. csd_test3 | **0.664** | 0.630 | 0.624 | 0.627 | 0.633 |
| 4. tonas_test | 0.161 | 0.161 | 0.165 | 0.180 | **0.197** |

**Error types, baseline → decoder only → full fine-tune** (share of reference notes):

| Test set | correct | onset > 50 ms off | wrong pitch | merged | split | missed |
|---|---|---|---|---|---|---|
| N20EMv2 | 69.7 → 75.5 → 78.6% | 5.6 → 4.0 → 3.0% | 12.4 → 11.0 → 10.5% | 6.3 → 6.0 → 4.9% | 4.2 → 1.4 → 1.1% | 2.5 → 2.6 → 2.3% |
| CSD English | 68.4 → 71.4 → 75.6% | 18.7 → 16.6 → 13.4% | 2.9 → 3.4 → 2.7% | 6.3 → 5.7 → 5.8% | 2.5 → 1.2 → 0.9% | 2.0 → 2.3 → 2.0% |
| CSD Korean | 76.4 → 77.3 → 74.4% | 12.6 → 12.6 → 15.8% | 2.0 → 1.8 → 1.5% | 6.5 → 5.3 → 5.4% | 0.6 → 0.5 → 0.5% | 2.2 → 2.6 → 2.7% |
| TONAS | 17.3 → 16.5 → 18.1% | 9.9 → 7.8 → 5.6% | 13.0 → 10.2 → 10.7% | 45.6 → 54.2 → 54.1% | 4.2 → 1.7 → 1.3% | 13.8 → 12.3 → 12.0% |

## What we see (H1)
1. **Fine-tuning helps on English pop (tests 1–2).** These are the closest to the training data. The full fine-tune is best: +0.09 and +0.05 COnP.
2. **The biggest gain is in where notes end.** COnPOff rises from 0.43 to 0.75 on N20EMv2 and from 0.47 to 0.65 on CSD English. The baseline learned from other datasets, where notes end differently; fine-tuning teaches it how our labels end notes.
3. **Korean gets slightly worse with every variant** (COnP −0.02 to −0.03). Pitch stays right, but more note starts are over 50 ms off (12.6% → 15.8%). The model learns the timing of the English CSD songs, and it does not carry over to Korean, although the singer is the same. Checked without listening in [`korean_forgetting.md`](../error_analysis/korean_forgetting.md) (`tools/korean_forgetting.py`):
   - **Fine-tuning moves note starts about 10 ms earlier on every CSD song.** The median start error on CSD English goes from +15 ms (the baseline is late) to +3 ms with the full fine-tune, which helps. On Korean the baseline was already centred (0 ms), so the same move makes starts early (−10 ms): early starts (more than 50 ms) go from 5.5% to 11.5% of the matched notes, late ones from 8.4% to 5.8%. 90% of the 98 Korean recordings move earlier (paired Wilcoxon p < 1e-14).
   - **It doesn't depend on the note.** The Korean notes whose start goes from right to off have the same length, the same share of legato notes and the same pitch jump from the previous note as those that stay right. It is a change in how the model times this voice, not a problem with some kind of note.
   - **One offset doesn't explain all of it.** Moving all of the full fine-tune's notes back by 10 ms only brings Korean start errors from 15.8% to 15.4%, because the early tail also gets longer (5th percentile: −50 → −69 ms).
   - **Link to forgetting (lecture 8 and the post-training lab):** fine-tuning on the new data (English songs) overwrites a behaviour the model had (timing that was right for Korean). The variants that change the encoder forget: LoRA rank 4 (−0.018 COnP, starts −5 ms), LoRA rank 16 (−0.029, −10 ms) and full (−0.030, −10 ms). Decoder-only, with the encoder frozen, moves Korean starts by only −2 ms and doesn't forget (+0.004), but it also learns less English timing (point 7). This matches the slide "LoRA learns less and forgets less", with one difference: what counts is *which* weights change, not how many. LoRA rank 4 trains 90 times fewer weights than decoder-only but forgets more, because its adapters sit in the encoder's attention too.
   - Not explained: the baseline is only +2 ms late on the English training songs, so the move is not simply copying an offset in the training labels.
4. **TONAS barely changes.** Training on pop makes the model write long, steady notes: merged notes go from 46% to 54% (59% with LoRA). Only the full fine-tune gains a little.
5. **LoRA rank 4 keeps about 80% of the full fine-tune's gain** on tests 1–2 (+0.055 against +0.070 COnP on average) with 160 times fewer trained parameters. Rank 16 is no better than rank 4.
6. **On N20EMv2 the wrong pitches drop only a little** (12.4% → 10.5%). Most are probably amateur singers being off-pitch, which training can't fix.
7. **Decoder only (added after the midterm feedback): the decoder gives part of the gain, the encoder the rest.**
   - On tests 1–2 it gains +0.043 COnP on average: about 60% of the full fine-tune's +0.070, and less than LoRA rank 4 (+0.055), which also adapts the encoder's attention.
   - It fixes almost all the **split notes** (N20EMv2 4.2% → 1.4%; full: 1.1%). Splitting a note is a decision about which tokens to write, so the decoder can learn it alone.
   - The **note-start timing** improves much less (CSD English: onset errors 18.7% → 16.6%; full: 13.4%) and so do **note ends** (COnPOff on N20EMv2: 0.70 against 0.75). Where notes start and end is heard in the audio, so it needs the encoder.
   - It is the **only variant that doesn't lose on Korean** (COnP 0.830 against 0.826; onset errors unchanged at 12.6%, against 15.8% with full). So the timing that doesn't carry over to Korean is learned in the encoder.
   - It trains in 56 min with 7.6 GB, against 91 min and 11.7 GB for the full fine-tune: no gradients go through the encoder.

## Gaussian time loss (decoder only + soft time targets)

Jue's change to the decoder's training loss (`08_train.py --variant decoder_gauss`): for the 206 time ("shift") tokens, the one-hot target of the cross-entropy becomes a Gaussian over the neighbouring shift ids (σ = 2 steps = 20 ms), so a note start 10 ms off costs less than one 500 ms off. Everything else is as the decoder-only run above (same start, frozen encoder, data, steps, lr, checkpoint choice on valid), so the comparison with decoder-only isolates the loss. Trained by Erulan on 12 Dec (51 min, best checkpoint step 6,000), tested on the 6 test sets with 05 and 06 (`outputs/decoder_gauss/`). Full tables, paired Wilcoxon tests (Holm over the 6 test sets) and start-error statistics: [`gaussian_loss_results.md`](gaussian_loss_results.md) (`tools/gauss_comparison.py`).

**COnP F1, decoder only → Gaussian loss** (bold: significant after Holm):

| Test set | COnP | Onset > 50 ms off | Starts within 20 ms (matched notes) |
|---|---|---|---|
| 1. N20EMv2 | 0.780 → 0.779 | 4.0 → 4.0% | 82.8 → 75.5% |
| 2. CSD English | 0.762 → 0.756 | 16.6 → 16.0% | 50.1 → 50.5% |
| 3. CSD Korean | 0.830 → **0.814** (p_holm 0.004) | 12.6 → **13.9%** | 48.7 → 46.3% |
| 4. TONAS | 0.307 → **0.325** (p_holm 0.036) | 7.8 → **6.9%** | 50.7 → 51.7% |
| Opencpop | 0.719 → 0.713 | 15.2 → 15.7% | 61.8 → 53.1% |
| ISMIR2014 | 0.755 → **0.733** (p_holm 0.019) | 6.1 → **8.3%** | 63.0 → 56.0% |

8. **The Gaussian time loss brings no overall gain.** On N20EMv2 valid it ties decoder-only (COnP 0.710 against 0.712), and on the test sets it is equal on N20EMv2, CSD English and Opencpop, worse on CSD Korean (−0.015) and ISMIR2014 (−0.022), and better on TONAS (+0.019). Each of these three differences is significant after Holm correction.
   - **It makes precise starts less precise.** The share of matched notes that start within 20 ms of the label drops on N20EMv2 (82.8 → 75.5%), Opencpop (61.8 → 53.1%) and ISMIR2014 (63.0 → 56.0%), and the median start error grows by 3–6 ms there. With a target 20 ms wide, the model learns a wider distribution over the time tokens, and its most likely token is no longer always the exact one. Where many starts were already within a few steps of the label, this costs more than it gains. On ISMIR2014 and Korean, where the starts were already a bit early (median −14 and −2 ms), they also move earlier (−16 and −8 ms), and more of them cross the 50 ms limit.
   - **It helps on flamenco.** On TONAS (flamenco, where decoder-only had 54% merged notes), 76.5 → 80.7% of the matched starts fall within 50 ms, merged notes drop 54.2 → 52.9%, and COnP and COnPOff reach the full fine-tune (0.325 / 0.198 against 0.325 / 0.197) with a frozen encoder. Probably because a soft target rewards a start 2–3 steps off, where one-hot cross-entropy treats it like one 100 steps off; on flamenco, where the onsets are hard to hear, that pulls more starts inside 50 ms.
   - **It doesn't fix what it was aimed at.** The largest start error, on CSD English (16.6% of the notes more than 50 ms off), stays the same (16.0%, n.s.). Those starts are a median 66 ms off (89% of them 50–100 ms, 84% late: the label starts when the voice leaves the old pitch, the model when it reaches the new one, see [`error_examples.md`](../error_analysis/error_examples.md)). That is 2.5–5 σ from the label, where the Gaussian target is almost zero, so the loss treats them like the one-hot loss does.
   - **For the report:** our own change to a course objective (lecture 4, cross-entropy with a soft target), with a negative result on 5 of 6 test sets and a gain on flamenco. A smaller σ (e.g. 1 step) or a loss that weighs only the far-off starts would be the next things to try. The label errors in ISMIR2014 hit both models the same way, so the comparison between them holds there even if the absolute scores are less reliable.
   - Caveat: decoder-only was tested on an RTX 5080, the Gaussian loss on an RTX 3050 Ti. Rescoring the same checkpoint on two GPUs moved COnP on valid by 0.001 (0.710 → 0.711), far below the differences above.

## Speed settings on the fine-tuned models (H2)

The full fine-tune and LoRA rank 4, each with 16-bit weights (bfloat16), batch 32, and both. COnP F1 per test set; time and memory over the 4 test sets.

| Model | Setting | Test 1 | Test 2 | Test 3 | Test 4 | Time per min of audio | Peak GPU memory |
|---|---|---|---|---|---|---|---|
| Full fine-tune | 32-bit, batch 8 | 0.809 | 0.787 | 0.796 | 0.325 | 1.94 s | 1.5–1.7 GB |
| | bfloat16, batch 8 | 0.807 | 0.794 | 0.795 | 0.324 | 2.32 s | **1.0 GB** |
| | 32-bit, batch 32 | 0.809 | 0.786 | 0.796 | 0.325 | 1.18 s | 3.0–6.4 GB |
| | **bfloat16, batch 32** | 0.808 | 0.791 | 0.797 | 0.323 | **1.17 s** | 2.0–3.6 GB |
| LoRA rank 4 | 32-bit, batch 8 | 0.789 | 0.777 | 0.808 | 0.282 | 1.97 s | 1.5 GB |
| | bfloat16, batch 8 | 0.789 | 0.775 | 0.808 | 0.289 | 2.27 s | **1.0 GB** |
| | 32-bit, batch 32 | 0.789 | 0.778 | 0.808 | 0.282 | 1.13 s | 3.0–5.5 GB |
| | **bfloat16, batch 32** | 0.789 | 0.773 | 0.810 | 0.290 | **1.13 s** | 2.0–3.6 GB |

1. **The fine-tuned models behave like the baseline.** Batch 32 is about 40% faster than batch 8 with the same notes (COnP within 0.001). bfloat16 saves about a third of the memory, keeps the scores within 0.01, and is not faster at batch 8.
2. **bfloat16 with batch 32 is the best setting so far:** as fast as 32-bit batch 32, with about 40% less memory (3.6 against 6.4 GB at most), and every score within 0.01 of the 32-bit model.
3. **Merged LoRA costs nothing at inference:** LoRA rank 4 runs at the same speed and memory as the full fine-tune and the baseline, because its weights are merged into the model.
4. **Caveat:** the batch-8, 32-bit rows were timed on 4 Dec and the others on 7 Dec, on the same computer. Timings vary by about 5% between days.
5. INT8, the KV cache and unmerged LoRA are in the next section.

## Decoder speed: KV cache, unmerged LoRA, CPU and INT8 (H2, 9 Dec)

All on CSD test 2 (20 English songs, 27.5 min of audio), one run after another on an idle computer. Time is per minute of audio. Results: `outputs/speed/<run>/csd_test2/`.

| Model | Device | Setting | COnP | COnPOff | Time per min | Model size | Peak memory |
|---|---|---|---|---|---|---|---|
| Baseline | GPU | 32-bit, batch 8 | 0.734 | 0.468 | 2.13 s | 180 MB | 1.5 GB GPU |
| | GPU | no KV cache | 0.734 | 0.468 | 2.15 s | 180 MB | 1.5 GB GPU |
| | CPU | 32-bit | 0.734 | 0.468 | 13.2 s | 180 MB | 3.0 GB RAM |
| | CPU | no KV cache | 0.734 | 0.468 | **45.5 s** | 180 MB | 2.6 GB RAM |
| | CPU | INT8 | 0.734 | 0.462 | 12.6 s | **50 MB** | 3.1 GB RAM |
| Full fine-tune | GPU | 32-bit, batch 8 | 0.787 | 0.645 | 2.07 s | 180 MB | 1.5 GB GPU |
| | GPU | no KV cache | 0.788 | 0.646 | 2.08 s | 180 MB | 1.5 GB GPU |
| | GPU | batch 32 | 0.786 | 0.644 | 1.12 s | 180 MB | 5.5 GB GPU |
| | GPU | batch 32, no KV cache | 0.786 | 0.644 | **1.71 s** | 180 MB | 5.5 GB GPU |
| | GPU | bfloat16, batch 32 | 0.791 | 0.644 | **1.08 s** | 90 MB | 3.6 GB GPU |
| | CPU | 32-bit | 0.788 | 0.646 | 12.8 s | 180 MB | 3.0 GB RAM |
| | CPU | INT8 | 0.779 | 0.628 | 12.1 s | **50 MB** | 3.1 GB RAM |
| LoRA rank 4 (last step) | GPU | merged | 0.764 | 0.610 | 2.05 s | 180 MB | 1.5 GB GPU |
| | GPU | not merged | 0.764 | 0.609 | **2.62 s** | 181 MB | 1.5 GB GPU |

The full fine-tune with INT8 on the CPU was also run on N20EMv2 test: COnP 0.800 against 0.809 for 32-bit on the GPU, at 11.4 s per minute.

1. **The KV cache matters when decoding is the slow part.**
   - A batch of 8 pieces needs only about 35 decoding steps, because the pieces are short (2 s each). On the GPU at batch 8, the encoder and audio loading take most of the time, so the cache changes nothing (2.07 against 2.08 s).
   - At batch 32, decoding is a bigger share: without the cache it is 53% slower (1.71 against 1.12 s).
   - On the CPU, every step without the cache runs the whole decoder again on all earlier tokens: 3.4 times slower (45.5 against 13.2 s).
2. **The cache does not change the notes.** On the CPU the MIDI files are byte-identical with and without it, and `scripts/tests/test_kv_cache.py` checks that the tokens are the same. On the GPU, 2 of 20 files differ slightly (COnP within 0.001). This is rounding: the GPU sums in a different order for different matrix shapes, as it does between batch 8 and batch 32.
3. **Merge LoRA before inference.** Left unmerged, each LoRA layer runs two extra small matrix products: 28% slower (2.62 against 2.05 s) for the same notes (7 of 20 files differ by rounding, COnP within 0.001). Merged, it costs nothing.
   - Here both use the weights from the last training step, because the adapters are saved at the end of training. The best LoRA rank 4 checkpoint (step 8000, COnP 0.777) is the one in the tables above.
4. **The CPU is about 6 times slower than the GPU** (13 against 2.1 s per minute), but still 4.5 times faster than real time.
5. **INT8 makes the model 3.6 times smaller (180 to 50 MB) but hardly faster on the CPU (5%).**
   - Only the `nn.Linear` layers are converted (dynamic quantization, 450 layers); the time also goes to audio loading, the spectrogram and the encoder's other layers.
   - Quality loss: COnP −0.009 and COnPOff −0.017 for the full fine-tune; COnP unchanged and COnPOff −0.006 for the baseline.
   - Peak memory does not fall, because the 32-bit model is loaded before it is converted.
6. **Best settings:** bfloat16 with batch 32 on a GPU (1.08 s per minute); INT8 on a CPU when the model size matters.

**Update (11 Dec):** decoding only the singing channel, with bfloat16 at batch 64 and silent pieces skipped, brings this to 0.79 s per minute of audio with the same quality (2.01 s for the official setting, timed the same day). Decoding only the singing channel helps on the CPU (1.3–1.5 times faster), not on the GPU. See [`../decoding/decoding_results.md`](../decoding/decoding_results.md) and `notebooks/06_improvements.ipynb`.

## Files
```
outputs/
├── lora4/, lora16/, decoder/, full/   one folder per fine-tuned model
├── decoder_gauss/                 the Gaussian time loss: the same files, plus valid/best/ (best.ckpt scored again on another GPU)
│   ├── run_info.json              settings, trained parameters, training time, best checkpoint
│   ├── train_log.csv              training loss every 5 steps
│   ├── valid_scores.csv           scores on N20EMv2 valid at each checkpoint
│   ├── valid/                     the validation transcriptions behind those scores
│   └── <test set>/                midi/, timing.csv, run_info.json, scores.csv (as in baseline/)
├── full_bf16/, full_batch32/, full_bf16_batch32/      the full fine-tune with the speed settings
├── lora4_bf16/, lora4_batch32/, lora4_bf16_batch32/   the same for LoRA rank 4
├── speed/<run>/csd_test2/      the decoder speed runs of 9 Dec (KV cache, unmerged LoRA, CPU, INT8)
└── fine_tuning/
    ├── fine_tuning_results.md     this file
    ├── gaussian_loss_results.md   Gaussian time loss vs decoder-only (and .csv), from tools/gauss_comparison.py
    └── figures/                   10 to 15, from notebooks/04_fine_tuning.ipynb
```
The checkpoints are not in git (188–561 MB each). They are in `yourmt3/amt/logs/2024/g8_<variant>/checkpoints/` on Erulan's computer.

## How to reproduce
From the project folder, after scripts 01–04 and 07:
```bash
for v in lora4 lora16 decoder full; do
  .venv/Scripts/python.exe scripts/08_train.py --variant $v
  for t in n20emv2_test csd_test2 csd_test3 tonas_test opencpop_test; do
    .venv/Scripts/python.exe scripts/05_transcribe.py --test-set $t --checkpoint g8_$v@best.ckpt --run-name $v
    .venv/Scripts/python.exe scripts/06_score.py --test-set $t --run $v
  done
done
```
For the speed settings, add the options to 05 and change the run name, e.g. for `full_bf16_batch32`:
```bash
.venv/Scripts/python.exe scripts/05_transcribe.py --test-set csd_test2 --checkpoint g8_full@best.ckpt --precision bf16 --batch-size 32 --run-name full_bf16_batch32
.venv/Scripts/python.exe scripts/06_score.py --test-set csd_test2 --run full_bf16_batch32
```
For the decoder speed runs, the run name is `speed/<run>` and the options are:
| Run | Options |
|---|---|
| `*_no_kv_cache` | `--no-kv-cache` |
| `*_cpu` | `--device cpu` |
| `*_cpu_int8` | `--device cpu --precision int8` |
| `full*` | `--checkpoint g8_full@best.ckpt` |
| `lora4_merged` | `--checkpoint g8_lora4@last.ckpt` |
| `lora4_unmerged` | `scripts/09_unmerged_lora.py --experiment g8_lora4` (the same options as 05) |

A new training run may give slightly different weights and scores.
