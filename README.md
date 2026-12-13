# Fine-tuning YourMT3+ for vocal-to-MIDI transcription

[![CI](https://github.com/Erulan123/GEN_AI_project/actions/workflows/ci.yml/badge.svg)](https://github.com/Erulan123/GEN_AI_project/actions/workflows/ci.yml)

MSGAI 2026, Group 8: Elise Høimyr · Jue Wang · Erulan Ibraimov

YourMT3+ (Chang et al. 2024) is an open encoder-decoder transformer that already turns music into MIDI notes.
In this project we adapt it to **singing**. We have two questions:
- **H1, adaptation:** does fine-tuning make it better at singing, and which part of the model should we train?
  We compare LoRA (rank 4 and 16), a **decoder-only** fine-tune (the encoder is frozen) and a full fine-tune.
- **H2, inference:** what do we win or lose in speed, memory and quality with 16-bit weights, bigger batches, INT8,
  merged LoRA and the decoder's **KV cache**? And how much faster is it if we **only decode the singing channel**,
  since that's the only one we score anyway?

We test on 6 test sets, one of them is the public **ISMIR2014** benchmark. We also compare with an outside baseline
(**Basic Pitch**) and three published systems, with 95% confidence intervals and paired significance tests.

Plan: [docs/proposal.pdf](docs/proposal.pdf) (what changed since then: [Project history](#project-history)). Course
rules: [docs/project_guidelines.md](docs/project_guidelines.md).

## The problem

Most of us have noticed that voice-to-text models are getting better and better. Voice-to-MIDI models are a
comparable tool, but for musicians: you sing a melody and you get the notes. However, they are a lot further behind.
Even the best ones consistently make errors that have to be fixed manually.

**Who it is for:** music producers and songwriters who want to simply sing or hum the notes they have in mind and
have them directly in their DAW (the software used to make a song, for example Ableton Live), instead of writing the
score manually. It is also useful for people who build singing datasets and need the notes.

| | |
|---|---|
| Input | A recording of one singing voice, without instruments |
| Output | A MIDI file with the pitch, the onset and the offset of each sung note |

**What we want:**
- The right pitch, without octave errors.
- One sung note gives one MIDI note. Vibrato or a slide should not cut it into several notes.
- Onsets within 50 ms of the reference, which is the standard tolerance.

Full songs with instruments, several voices and lyrics are out of scope: we only look at the voice alone.

## Why YourMT3+

YourMT3+ has an encoder that reads the audio, in pieces of about 2 seconds, and a decoder that writes the notes one
token at a time, the same way a language model writes words. So it is a generative model, and what we learned in the
course applies to it directly. It is small (about 46M parameters), its training code and checkpoints are public, and
it can transcribe singing directly, which most open transcription models can't.

**Tuners work well, so why would a transcription model fail?** A tuner only has to say which pitch it hears right
now. A transcription model also has to decide where each note starts and stops, and that is where it goes wrong.
When we sing, the pitch moves inside a note (vibrato, slides), so the model can cut one note into several, or merge
two notes into one.

1. **It has seen very little singing.** It was trained on 10 datasets, and only 2 of them contain singing (MIR-ST500
   and CMedia). Both are pop songs with instruments. A voice alone, other languages, children or amateur singers are
   new to it. So none of our datasets were used to train it.
2. **Its note starts are not precise.** In the paper, the singing score on MIR-ST500 is 70.6 (onset F1) when a note
   may be 50 ms off, but 81.1 when it may be 100 ms off. So a lot of notes are found, but placed 50 to 100 ms too
   early or too late.

## Results

COnP F1 (a note is correct if it starts within 50 ms with the right pitch) / COnPOff F1 (it must also end at the
right time), averaged over the recordings of each test set:

| Model | Trained weights | 1. N20EMv2 (amateurs) | 2. CSD English (new songs) | 3. CSD Korean (new language) | 4. TONAS (flamenco) | Opencpop (extra, Mandarin) |
|---|---|---|---|---|---|---|
| Baseline (official model) | 0 | 0.722 / 0.428 | 0.734 / 0.468 | 0.826 / 0.664 | 0.292 / 0.161 | 0.691 / 0.447 |
| LoRA rank 4 | 0.29 M | 0.789 / 0.725 | 0.777 / 0.626 | 0.808 / 0.630 | 0.282 / 0.161 | **0.722** / 0.541 |
| LoRA rank 16 | 1.2 M | 0.791 / 0.728 | 0.777 / 0.636 | 0.797 / 0.624 | 0.294 / 0.165 | 0.696 / 0.504 |
| Decoder only | 26 M | 0.780 / 0.701 | 0.762 / 0.584 | **0.830** / 0.627 | 0.307 / 0.180 | 0.719 / 0.499 |
| Decoder only + Gaussian time loss | 26 M | 0.779 / 0.705 | 0.756 / 0.583 | 0.814 / 0.633 | **0.325 / 0.198** | 0.713 / 0.514 |
| Full fine-tune | 47 M | **0.809 / 0.749** | **0.787 / 0.645** | 0.796 / 0.633 | **0.325** / 0.197 | 0.699 / **0.545** |

![Quality of the five models](outputs/final/figures/16_quality_matrix.png)

- **The full fine-tune is the best on English singing,** which is what we care about most. The biggest gain is on
  where the notes end: COnPOff on N20EMv2 goes from 0.428 to 0.749.
- **Decoder only gains less than LoRA,** even if it trains 89 times more weights. LoRA also changes the encoder,
  and that's where the start and the end of a note are heard. But the decoder alone does fix **split notes** (when
  one sung note is written as two): on N20EMv2 they go from 4.2% to 1.4% of the notes.
- **Decoder only is the only model that doesn't get worse on Korean,** because its encoder doesn't change.
- **The Gaussian time loss (Jue) brings no overall gain.** Compared with decoder-only, which differs only by the
  loss, it is equal on N20EMv2, CSD English and Opencpop, worse on CSD Korean (−0.015 COnP) and ISMIR2014 (−0.022),
  and better on TONAS (+0.019, where it ties the full fine-tune), all three significant after Holm correction. It
  makes precise starts less precise (starts within 20 ms on N20EMv2: 82.8% → 75.5%), and the late starts on CSD
  English it was aimed at are 50–100 ms off, too far for σ = 20 ms. Details in
  [gaussian_loss_results.md](outputs/fine_tuning/gaussian_loss_results.md) and point 8 of
  [fine_tuning_results.md](outputs/fine_tuning/fine_tuning_results.md).
- **The gains also hold on a public benchmark that none of the models saw:** ISMIR2014 (38 melodies by untrained
  singers, 14 of them are children). There the gain is significant for every fine-tune (paired Wilcoxon,
  Holm-corrected). On CSD English (20 songs) it's not: +0.053 COnP for the full fine-tune, Holm p = 0.12.

ISMIR2014, with the three published systems scored by our same script (COn / COnP / COnPOff F1):

| System | COn | COnP | COnPOff |
|---|---|---|---|
| Ryynänen & Klapuri 2008 | 0.645 | 0.477 | 0.308 |
| Gómez & Bonada 2013 | 0.660 | 0.557 | 0.401 |
| Melotranscript (commercial) | 0.634 | 0.573 | 0.471 |
| Basic Pitch (Spotify, 2022) | 0.593 | 0.524 | 0.345 |
| YourMT3+ baseline | 0.879 | 0.707 | 0.465 |
| Decoder only | 0.909 | 0.755 | 0.590 |
| Decoder only + Gaussian time loss | 0.882 | 0.733 | 0.583 |
| Full fine-tune | **0.915** | **0.780** | **0.644** |

Basic Pitch is below the YourMT3+ baseline on all 6 test sets (for example COnP 0.371 against 0.722 on N20EMv2).

Speed on CSD English (20 songs, 27.5 min of audio), with the full fine-tune unless it says otherwise:

| Setting | Time per minute of audio | Note |
|---|---|---|
| GPU, 32-bit, batch 8 (the official setting) | 2.07 s | |
| GPU, bfloat16, batch 32 | **1.08 s** | the fastest of these; COnP within 0.01 |
| GPU, without the KV cache, batch 8 / batch 32 | 2.08 s / 1.71 s | 1.00x / 1.53x slower: a 2 s piece needs only ~35 decoding steps |
| LoRA rank 4, merged / not merged | 2.05 s / 2.62 s | merging saves 28% |
| CPU, 32-bit (baseline) | 13.24 s | about 6 times slower than the GPU |
| CPU, without the KV cache (baseline) | 45.54 s | 3.44x slower |
| CPU, INT8 | 12.07 s | model 180 → 50 MB; COnP 0.788 → 0.779 |

### Faster decoding for singing

YourMT3+ decodes 13 instrument channels for every 2 s piece, but we only keep singing. So `--singing-only` decodes
just the singing channel, `--constrain` also blocks every token a sung melody can't need, and `--skip-silence 40`
skips the quiet pieces. Full fine-tune, CSD English, time per minute of audio. The GPU numbers are
averages of 3 rounds in which the settings took turns (11 Dec):

| Setting | All 13 channels | Singing only |
|---|---|---|
| GPU, 32-bit, batch 8 (official) | 2.01 s | |
| GPU, bfloat16, batch 32 / 64 / 128 | 1.05 / 1.00 / 1.01 s | 1.03 / 0.98 / 1.02 s |
| GPU, everything together ("fast": singing only, constrain, skip silence, bfloat16, batch 64) | | **0.79 s** |
| CPU, 32-bit, batch 8 (two runs) | 12.76 / 11.05 s | **8.50 / 8.41 s** |

- **"Fast" is 2.5 times faster than the official setting** (0.79 against 2.01 s) **with the same quality** (COnP 0.791
  against 0.787). Most of that comes from bfloat16 and bigger batches: compared to bfloat16 at batch 32, it's 1.3 times
  faster.
- **Singing-only doesn't make the GPU faster** at any batch size we tested: a decoding step takes about 9 ms whether
  it has 8 rows or 104. Also the peak GPU memory comes from the encoder, not from the KV cache (which is 13× smaller).
- **On the CPU, singing-only is 1.3–1.5 times faster.**
- **Singing-only gives the same notes:** on the CPU (32-bit) all 2,763 singing notes of the 20 songs are identical, and
  on the GPU it's within 0.0006 COnP over all 5 models and 6 test sets (no significant difference).
- **`--constrain` doesn't change anything:** the models never write singing as the "choir" program it blocks (0 of
  137,270 notes), so there was nothing to fix. We report it as a negative result.

### Post-processing: two rules that don't help

`scripts/12_postprocess.py` corrects the full fine-tune's notes with the singing audio: the **split rule** cuts a note
at a strong onset inside it (against merged notes), and **onset snapping** moves each note start to the nearest strong
onset-strength peak (against starts more than 50 ms off). Thresholds were tuned on N20EMv2 valid only. COnP F1 of the
full fine-tune, and the change in the error each rule targets:

| Rules | 1. N20EMv2 | 2. CSD English | 3. CSD Korean | 4. TONAS | Opencpop | ISMIR2014 |
|---|---|---|---|---|---|---|
| None (full fine-tune) | 0.809 | 0.787 | 0.796 | 0.325 | 0.699 | 0.780 |
| Split rule | 0.808 (merged −4, split +4) | 0.785 (−8, +27) | 0.796 (−55, +40) | 0.325 (−10, +4) | 0.699 (0, +5) | 0.780 (0, +7) |
| Onset snapping | 0.804 (start off +19) | 0.775 (+44) | 0.794 (+35) | 0.324 (+3) | 0.709 (−22) | 0.777 (+2) |
| Both | 0.803 | 0.772 | 0.794 | 0.324 | 0.710 | 0.777 |

- **Onset snapping makes note starts worse on 5 of 6 test sets.** The onset-strength peak comes about 26 ms after
  the sung onset, while the fine-tuned model's starts are already precise (median −0.5 ms on N20EMv2 valid).
- **The split rule trades merged notes for split notes** on every test set, and COnP doesn't move. On TONAS it fixes
  only 10 of 1,614 merged notes.
- **So both rules are off by default** and reported as negative results. The audio curves (pYIN) would also cost
  9.8 s per minute of audio on one CPU core, more than the whole transcription on the GPU.

Details: [outputs/postprocess/rule_check.md](outputs/postprocess/rule_check.md).

**Four more rules (11 Dec), tuned the same way on N20EMv2 valid, each checked alone on the test sets.** Change in
COnP F1 against the full fine-tune, with a paired Wilcoxon test over the recordings (Holm-corrected, * = p < 0.05):

| Rule (error it targets) | 1. N20EMv2 | 2. CSD English | 3. CSD Korean | 4. TONAS | Opencpop | ISMIR2014 |
|---|---|---|---|---|---|---|
| Delete notes < 50 ms (fake notes), no audio needed | +0.004* | +0.002* | +0.001* | +0.001* | +0.001 | +0.004* |
| Delete notes < 50 ms or less than half voiced (pYIN) | +0.004* | +0.003* | +0.002* | −0.004 | +0.001 | +0.004* |
| pYIN pitch check (wrong pitch) | −0.002 | −0.003 | +0.001* | −0.032* | −0.002 | +0.008 |
| Merge same-pitch neighbours (split notes) | −0.001 | −0.007* | −0.006* | −0.023* | −0.007* | −0.004 |
| Count the other instruments' notes as singing (missed notes) | 0.000 | −0.000 | −0.004 | −0.000 | 0.000 | −0.005 |

- **Deleting very short notes is the only rule that helps**, and it needs no audio. But it mostly turns short
  wrong-pitch notes into missed ones (on N20EMv2: wrong pitch −43, missed +50), so the user's work barely changes
  (−0.04 to −0.31 edits per minute, see below). It is off by default; switch it on with `--delete --delete-voiced 0`.
- **The pYIN check** helps on valid (0.7352 → 0.7374) but not on the test sets: the model's pitch is more often right
  than pYIN's on every test set (`tools/tune_postprocess.py --pitch-agreement`), and on TONAS pYIN
  jumps an octave.
- **The merge rule** creates far more merged notes than it fixes split ones: the model separates real repeated notes
  by gaps of a few ms.
- **Counting the other instruments as singing** adds fake notes (up to +235) and finds almost no missed note, like
  `--constrain`.

Tables: [rule_check_extra.md](outputs/postprocess/rule_check_extra.md),
[rule_significance.md](outputs/postprocess/rule_significance.md) and
[tuning_valid_extra.csv](outputs/postprocess/tuning_valid_extra.csv).

### Corrections a user needs per minute of audio

`06_score.py` also counts the edits a user needs in a piano roll to fix the transcription (one edit = one mouse
action: wrong pitch, start off, missed, extra, merged per sung note = 1; a note split in n pieces = n), per minute of
audio (`edits_per_minute`, and `edits_per_minute_with_lengths`, which adds one edit per note whose end is off):

| System | 1. N20EMv2 | 2. CSD English | 3. CSD Korean | 4. TONAS | Opencpop | ISMIR2014 |
|---|---|---|---|---|---|---|
| Basic Pitch | 97.0 | 95.0 | 73.5 | 190.9 | 80.9 | 99.0 |
| Baseline | 29.3 | 36.4 | 25.8 | 132.9 | 53.5 | 44.3 |
| Decoder only | 21.8 | 31.9 | **24.6** | 127.8 | **47.4** | 35.7 |
| Full fine-tune | **18.9** | **26.9** | 27.7 | **123.9** | 49.5 | **32.8** |

The full fine-tune saves the user about 10 edits per minute on N20EMv2 and CSD English, and 11 on ISMIR2014. With the
note lengths counted, the gain is larger (N20EMv2: 54.2 → 22.2). On CSD Korean it needs 2 more edits per minute than
the baseline (forgetting). All systems, with 95% intervals: [edits_per_minute.md](outputs/final/edits_per_minute.md),
figure 27.

### Errors at the borders of the 2-second pieces

YourMT3+ transcribes 2.048 s pieces one at a time. `tools/piece_borders.py` checks whether errors pile up at the
borders. **Note starts are not off more often near a border**, but **a sung note that starts less than 50 ms before a
border is missed 24–27% of the time** (all models), against 3% for notes inside one piece: the note is barely in the
first piece, and already sounding at the start of the next. Notes that start less than 100 ms before a border cause
about 22% of all missed notes beyond the usual rate (full fine-tune: from 11% on TONAS to 45% on CSD English).
Tables: [piece_borders.md](outputs/error_analysis/piece_borders.md), figure 26.

**Overlapping pieces fix it, with no retraining.** `05_transcribe.py --shift 1.024` puts 1.024 s of silence before the
audio, so the borders fall in the middle of the normal pieces, and moves the notes back. `13_overlap.py` then takes each
note from the normal run if it starts at least 0.512 s from a normal border, else from the shifted run (where two
same-pitch notes overlap at the join, it keeps one or cuts the first). With the full fine-tune, notes that start
< 50 ms before a border are missed **1.6%** of the time instead of 26.6%, missed notes overall fall from 1,050 to 656
(of 31,220), and COnP goes up on all 6 test sets (mean 0.699 → 0.715; N20EMv2 0.809 → 0.836, ISMIR2014 0.780 → 0.810),
significant per song on 3 of them: N20EMv2, CSD Korean and ISMIR2014 (paired Wilcoxon, Holm-corrected p < 0.05). CSD
English just misses it (p = 0.052), and TONAS and Opencpop show no significant difference. Edits per minute fall on
every set (N20EMv2 18.9 → 16.8). The cost is a second pass of the model and a few more merged notes (N20EMv2 268 → 295), where a recovered note is merged with its neighbour. The normal run redone on a
second GPU gave the same scores (±0.001). Tables: [overlap.md](outputs/error_analysis/overlap.md),
[piece_borders_overlap.md](outputs/error_analysis/piece_borders_overlap.md).

All the numbers and figures, and where they come from, are in
[notebooks/05_final_results.ipynb](notebooks/05_final_results.ipynb). For singing-only decoding, ISMIR2014, Basic
Pitch and the statistics, see [notebooks/06_improvements.ipynb](notebooks/06_improvements.ipynb). Details for each
experiment:
- [outputs/baseline/baseline_results.md](outputs/baseline/baseline_results.md)
- [outputs/overfit_test/overfit_test_results.md](outputs/overfit_test/overfit_test_results.md)
- [outputs/fine_tuning/fine_tuning_results.md](outputs/fine_tuning/fine_tuning_results.md) (H1, and H2 with the speed runs)
- [outputs/decoding/decoding_results.md](outputs/decoding/decoding_results.md) (singing-only, constrained and silence-skipping decoding)
- [outputs/final/statistics.csv](outputs/final/statistics.csv) and [comparisons.csv](outputs/final/comparisons.csv): confidence intervals and paired tests
- [outputs/audio_examples/](outputs/audio_examples/README.md): listen to the MIDI of each model

## What we changed from YourMT3+

We **don't edit** the YourMT3+ code (`yourmt3/`, which script 01 downloads), except for one thing: 07 adds our two
dataset entries at the end of its `data_presets.py`. Everything else is in our own scripts, which import YourMT3+:

| Change | Where | Why |
|---|---|---|
| Pinned YourMT3+ commit; only the 2 checkpoints we use are downloaded; Windows long paths | `01_setup_yourmt3.py` | the same code for everyone, 900 MB instead of 5 checkpoints |
| One note format for 4 datasets, checked for problems. TONAS tuning removed (singers are not at A = 440 Hz), Opencpop phonemes joined into notes, CSD kr039 excluded (labels 0.25 s late) | `03_make_splits.py`, `04_prepare_labels.py` | fair labels for every test set |
| Transcription as in the official demo, plus timing, GPU and CPU memory, model size | `05_transcribe.py` | quality and speed from the same run |
| `--precision bf16/fp16`, `--batch-size` | `05_transcribe.py` | H2 |
| `--precision int8 --device cpu`: dynamic INT8 quantization of the `nn.Linear` layers (Jue) | `05_transcribe.py` | H2 |
| `--no-kv-cache`: our copy of YourMT3+'s decoding loop (`task_cond_dec_generate`) that runs the decoder over the whole sequence at every step, swapped in when the model is loaded | `05_transcribe.py`, checked by `tests/test_kv_cache.py` | to measure what the KV cache saves |
| Our own scoring: COn / COnP / COnPOff with mir_eval, the error types (split, merged, wrong pitch, ...) and a timing-shift check | `06_score.py`, checked by `tests/test_scoring.py` | to see which errors each model makes and fixes |
| Our recordings in YourMT3+'s training format; dataset entries `g8` and `csd_debug` | `07_prepare_training_data.py` (based on Jue's `preprocess_csd.py`) | YourMT3+ only trains on registered datasets |
| A training script in place of YourMT3+'s `train.py`: CSV logging instead of Weights & Biases (which crashes), Windows data workers, absolute paths | `08_train.py` | `train.py` does not run on our setup |
| LoRA on the 124 attention layers (encoder and decoder), merged into the weights after training | `08_train.py` | H1: train few weights |
| Decoder-only fine-tune: spectrogram, pre-encoder and encoder frozen (BatchNorm too) | `08_train.py --variant decoder` | H1: how much comes from the decoder |
| Gaussian time loss (Jue): for the 206 time ("shift") tokens the one-hot target becomes a Gaussian over the neighbouring shift ids (σ = 2 steps = 20 ms), so a note start 10 ms off costs less than one 500 ms off; other tokens keep the usual cross-entropy. Swapped in by wrapping the model's `forward`, YourMT3+'s files unchanged | `08_train.py --variant decoder_gauss`, checked by `tests/test_gaussian_loss.py`; compared with decoder-only by `tools/gauss_comparison.py` | our own change to the decoder's training loss, aimed at note starts that are off |
| Best checkpoint chosen on N20EMv2 valid, every 2,000 steps | `08_train.py` | no choices made on a test set |
| LoRA with the adapters kept separate (not merged) | `09_unmerged_lora.py` | H2: what merging saves |
| `--singing-only`: the decoder runs only channel 11 (singing) of its 13 instrument channels, by passing only that channel's encoder output (13x fewer rows, 13x less KV cache, the same singing notes) | `05_transcribe.py`, checked by `tests/test_decoding.py` | H2: don't compute the 12 channels 06 throws away |
| `--constrain`: a logit mask that allows only solo-singing tokens (pitches C2-C6, program 100), built from YourMT3+'s vocabulary | `05_transcribe.py` | can a structural constraint fix wrong tokens? |
| `--skip-silence DB`: quiet 2 s pieces are not transcribed | `05_transcribe.py` | less work on pauses |
| ISMIR2014 benchmark (Molina et al. 2014) as a 6th test set, with the 3 published systems that come with it, scored by our 06 | `02`-`04`, `tools/published_transcriptions.py` | a public benchmark to compare with |
| Basic Pitch (Spotify) as an outside baseline, in its own environment | `10_basic_pitch.py` | a reference point outside YourMT3+ |
| Bootstrap confidence intervals and paired Wilcoxon tests (Holm-corrected) for every comparison | `11_statistics.py`, checked by `tests/test_statistics.py` | which differences are real |
| Shared paths and helpers (one place for test sets, singing programs, CSV and label reading, seeds) | `00_common.py` | no copied code between scripts |
| Grouped runs with retry and resume; profiling of encoder vs decoding loop; weight upload/download | `tools/run_experiments.py`, `tools/profile_decoding.py`, `tools/upload_weights.py`, `tools/download_weights.py` | reproducible runs, published weights |
| Synthesized MIDI next to the singing | `tools/make_audio_examples.py` | to hear the results |
| Summary figure of the approach (Jue): YourMT3+ in grey, our changes in teal | `tools/make_summary_figure.py` → `outputs/summary_figure/` | the summary figure the report needs |
| Post-processing with the singing audio: split rule, onset snapping, delete rule, merge rule, pYIN pitch check, other instruments as singing; tuned on N20EMv2 valid, all off by default | `12_postprocess.py`, `tools/tune_postprocess.py`, checked by `tests/test_postprocess.py` | can rules on the audio fix each error type? |
| "Edits per minute of audio": the corrections a user needs to fix a transcription by hand | `06_score.py`, `tools/edits_summary.py`, checked by `tests/test_scoring.py` | one number for the project goal |
| Errors at the 2.048 s piece borders; listening clips around chosen notes | `tools/piece_borders.py`, `tools/listening_clips.py`, `tools/error_figures.py` | is cutting the audio a cause of errors? |
| Why CSD Korean gets worse after fine-tuning: direction and size of the start errors per model | `tools/korean_forgetting.py` → `outputs/error_analysis/korean_forgetting.md` | forgetting (lecture 8): which weights change matters |
| Piano-roll examples of each error type with the sung pitch (pYIN); vibrato and slides in split and wrong-pitch notes | `tools/error_examples.py` → `outputs/error_analysis/error_examples.md`, `vibrato_slides_full.md` | the cause of each error type |
| Overlapping pieces: `--shift` (silence before the audio, notes moved back) and joining a normal and a shifted run away from the borders | `05_transcribe.py`, `13_overlap.py`, `tools/overlap_summary.py`, checked by `tests/test_overlap.py` | do the notes missed at the borders come back without retraining? |

The code was written with help from Claude Code (Anthropic); the git history shows who changed what.

## Setup

You need an **NVIDIA GPU** for scripts 05 and 08 (we used an RTX 5080, and 08 needs up to 12 GB). Everything else
also runs without one. The commands are for **Git Bash on Windows**, from the project folder. On Mac/Linux, just
write `.venv/bin/python` instead of `.venv/Scripts/python.exe`.

**1. Install the tools** (PowerShell), then open a new terminal:
```powershell
winget install --id Git.Git --silent
winget install --id Python.Python.3.11 --scope user --silent --accept-package-agreements --accept-source-agreements
winget install --id Gyan.FFmpeg --silent --accept-package-agreements --accept-source-agreements
```
```bash
git lfs install       # once; git-lfs comes with Git for Windows
py -3.11 --version    # Python 3.11.x
ffmpeg -version       # any version
```

**2. Get the code and create the Python environment.** Install torch first, because the lock file has its GPU
version, and that one isn't on the normal package index.
```bash
git clone https://github.com/Erulan123/GEN_AI_project.git
cd GEN_AI_project
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
.venv/Scripts/python.exe -c "import torch; print(torch.cuda.is_available())"    # True
```
If you don't have an NVIDIA GPU, install the normal torch (`pip install torch==2.7.1 torchaudio==2.7.1`), then
`pip install -r <(grep -v +cu128 requirements-lock.txt)`. All the MIDI outputs are already in `outputs/` anyway.

On **Linux or macOS** the same steps are:
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.7.1 torchaudio==2.7.1     # Linux + NVIDIA: add --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt                 # direct dependencies; requirements-lock.txt is our exact Windows environment
```

**Basic Pitch** (only for `scripts/10_basic_pitch.py`) needs TensorFlow, so it gets its own environment:
```bash
py -3.11 -m venv .venv-basicpitch
.venv-basicpitch/Scripts/python.exe -m pip install basic-pitch==0.4.0
```

**3. Download the model and the data, and prepare the labels:**
```bash
.venv/Scripts/python.exe scripts/01_setup_yourmt3.py      # ~1 min, 900 MB
.venv/Scripts/python.exe scripts/02_download_data.py      # ~13 GB, depends on your internet
.venv/Scripts/python.exe scripts/03_make_splits.py        # seconds
.venv/Scripts/python.exe scripts/04_prepare_labels.py     # seconds
```
CSD, N20EMv2 and ISMIR2014 download by themselves. For the other three datasets you need a file from the team.
Put it in the right place, then run 02 again:
- **TONAS** (test set 4): put the `TONAS` folder in `data/raw/tonas/`.
- **Opencpop** (extra test set): put `opencpop_segments.zip` in `data/raw/opencpop/`. The zip is encrypted. The
  password comes with the access email (ask Erulan), and it's never stored in the repo:
  `OPENCPOP_PASSWORD=<password> .venv/Scripts/python.exe scripts/02_download_data.py --dataset opencpop`
- **M4Singer** (not used in the results): put `m4singer.zip` in `data/raw/m4singer/`.

You can run every script again without problems: it skips what is already done or rewrites its own output.

**4. Check that everything works:**
```bash
.venv/Scripts/python.exe -m pytest -m "not slow and not gpu and not data"   # fast tests, no GPU or data (~15 s)
.venv/Scripts/python.exe -m pytest                                          # all tests (needs 01-04 and a GPU, ~30 s)
.venv/Scripts/python.exe -m ruff check                                      # lint
```
The tests are in `scripts/tests/`. They cover the scoring and error types (06), the label readers (04), LoRA,
freezing and the Gaussian time loss (08), the shared helpers (00), the statistics (11), the splits (03, `data`), the KV cache and singing-only
decoding (05, `slow`: about a minute on the CPU), and a smoke test on 2 recordings (05 + 06, `gpu`). If a test
needs something you don't have, it's skipped. CI (`.github/workflows/ci.yml`) runs the lint and the fast tests
on every push.
We checked these steps on a fresh clone with a new environment (9 Dec 2026): 03 and 04 gave byte-identical splits
and labels, and 05 + 06 gave the same MIDI and scores as the committed baseline. We didn't re-run 02 there, we
used the downloads we already had.

## Reproduce the results

The scores should match the result files exactly, but the timings change a bit between computers and days. A new
training run gives slightly different weights, so the scores after 08 can be a little different.

**Baseline** (~15 min on an RTX 5080):
```bash
for t in n20emv2_test csd_test2 csd_test3 tonas_test opencpop_test; do
  .venv/Scripts/python.exe scripts/05_transcribe.py --test-set $t
  .venv/Scripts/python.exe scripts/06_score.py --test-set $t
done
```

**Fine-tuning** (07 once, ~5 min; then 56-91 min of training per variant, plus ~10 min of validation):
```bash
.venv/Scripts/python.exe scripts/07_prepare_training_data.py
.venv/Scripts/python.exe scripts/08_train.py --variant decoder --quick     # 32 steps, to check that it runs
for v in lora4 lora16 decoder full; do
  .venv/Scripts/python.exe scripts/08_train.py --variant $v
  for t in n20emv2_test csd_test2 csd_test3 tonas_test opencpop_test; do
    .venv/Scripts/python.exe scripts/05_transcribe.py --test-set $t --checkpoint g8_$v@best.ckpt --run-name $v
    .venv/Scripts/python.exe scripts/06_score.py --test-set $t --run $v
  done
done
```
The Gaussian time loss (Jue) is trained and scored the same way, with `--variant decoder_gauss` (run name
`decoder_gauss`, checkpoint `g8_decoder_gauss@best.ckpt`); it differs from `decoder` only by the loss, so the two
can be compared directly. Add `ismir2014_test` to the test sets, then compare with
`.venv/Scripts/python.exe tools/gauss_comparison.py` (→ `outputs/fine_tuning/gaussian_loss_results.md`).
The overfit test (a check of the pipeline on 20 clips) is explained in
[outputs/overfit_test/overfit_test_results.md](outputs/overfit_test/overfit_test_results.md).

**Seeds:** 08 now sets the seed for Python, NumPy and PyTorch (`--seed`, default 1234). We trained our 4 models
before this option existed, so a new run gives slightly different weights. GPU training isn't bit-exact anyway.

**Skip training: download our weights.** `tools/upload_weights.py` prepares the 4 fine-tuned checkpoints with a
model card and checksums. Once they're on the Hugging Face Hub, this command puts them where 05 reads them:
```bash
.venv/Scripts/python.exe tools/download_weights.py --repo <user>/g8-yourmt3-singing
```

**Everything after training, in groups** (`tools/run_experiments.py`: each run is 05/10 then 06. If a run fails
it's tried once more, if it's already scored it's skipped, and the progress goes to
`outputs/experiments_progress.txt`):
```bash
.venv/Scripts/python.exe tools/run_experiments.py --group ismir2014          # 5 models on the benchmark
.venv/Scripts/python.exe tools/run_experiments.py --group decoding_speed     # all channels vs singing only (~25 min)
.venv/Scripts/python.exe tools/run_experiments.py --group decoding_quality   # 5 models x 6 test sets (~2.5 h)
.venv/Scripts/python.exe tools/run_experiments.py --group basic_pitch        # needs .venv-basicpitch
.venv/Scripts/python.exe tools/published_transcriptions.py                  # then 06 --run published/<system>
.venv/Scripts/python.exe tools/profile_decoding.py                          # encoder vs decoding loop
.venv/Scripts/python.exe scripts/11_statistics.py                           # confidence intervals and tests
.venv/Scripts/python.exe tools/tune_postprocess.py --tune                   # post-processing thresholds on N20EMv2 valid
.venv/Scripts/python.exe tools/tune_postprocess.py --check                  # each rule alone on every test set
.venv/Scripts/python.exe tools/tune_postprocess.py --tune-extra --check-extra --pitch-agreement   # the 11 Dec rules
.venv/Scripts/python.exe tools/edits_summary.py                             # edits per minute, rule tests
.venv/Scripts/python.exe tools/piece_borders.py                             # errors at the 2.048 s piece borders
.venv/Scripts/python.exe tools/korean_forgetting.py                         # why Korean gets worse after fine-tuning
.venv/Scripts/python.exe tools/gauss_comparison.py                          # Gaussian time loss vs decoder-only
.venv/Scripts/python.exe tools/error_examples.py                            # piano-roll examples per error type, vibrato and slides
# overlapping pieces: a run shifted by half a piece (for each test set), the two runs joined, then scored
.venv/Scripts/python.exe scripts/05_transcribe.py --test-set csd_test2 --checkpoint g8_full@best.ckpt --shift 1.024 --run-name full_shift
.venv/Scripts/python.exe scripts/13_overlap.py                              # full + full_shift → outputs/full_overlap/
.venv/Scripts/python.exe scripts/06_score.py --test-set csd_test2 --run full_overlap
.venv/Scripts/python.exe tools/piece_borders.py --runs full full_shift full_overlap --out-name piece_borders_overlap
.venv/Scripts/python.exe tools/overlap_summary.py                           # → outputs/error_analysis/overlap.md
.venv/Scripts/python.exe tools/error_figures.py                             # figures 26 and 27
.venv/Scripts/python.exe tools/listening_clips.py                           # clips to listen to → outputs/listening/
```
Add `--dry-run` to see the list of runs in a group.

**Speed runs** (H2): 05 with the options below, then 06 with the same run name. Run them one after the other, and
don't run anything else on the computer at the same time. For example:
```bash
.venv/Scripts/python.exe scripts/05_transcribe.py --test-set csd_test2 --checkpoint g8_full@best.ckpt --no-kv-cache --run-name speed/full_no_kv_cache
.venv/Scripts/python.exe scripts/06_score.py --test-set csd_test2 --run speed/full_no_kv_cache
.venv/Scripts/python.exe scripts/09_unmerged_lora.py --experiment g8_lora4 --test-set csd_test2 --run-name speed/lora4_unmerged
.venv/Scripts/python.exe scripts/06_score.py --test-set csd_test2 --run speed/lora4_unmerged
```
| Option of 05 | Effect |
|---|---|
| `--precision bf16` or `fp16` | 16-bit weights |
| `--batch-size 32` | 32 pieces at once (default 8) |
| `--no-kv-cache` | decoding without the KV cache |
| `--device cpu` | run on the CPU |
| `--device cpu --precision int8` | INT8 on the CPU |
| `--singing-only` | decode only the singing channel |
| `--singing-only --constrain` | and allow only solo-singing tokens |
| `--skip-silence 40` | skip pieces 40 dB quieter than the loudest |

The options of every run are in [fine_tuning_results.md](outputs/fine_tuning/fine_tuning_results.md#how-to-reproduce).

**Figures and audio:** the notebooks only read the results, so they don't need a GPU. Run them from `notebooks/`
(or open them in VS Code with the `.venv` kernel and click "Run All"):
```bash
cd notebooks
../.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace 05_final_results.ipynb
../.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace 06_improvements.ipynb
cd ..
.venv/Scripts/python.exe tools/make_audio_examples.py
```
At the end of notebooks 05 and 06 there is a check that every number in their text matches the result files.

## Repository structure

The scripts are numbered in the order they run, and each one only reads what the earlier scripts wrote. The first
line of every script says what it does.

    GEN_AI_project/
    ├── README.md                      this file
    ├── requirements.txt               direct dependencies; requirements-lock.txt: our exact environment;
    │                                  requirements-ci.txt: what CI needs
    ├── pyproject.toml                 ruff and pytest settings
    ├── LICENSE, CITATION.cff          MIT licence for our code; how to cite
    ├── .github/workflows/ci.yml       lint + fast tests on every push
    ├── docs/                          proposal.pdf, project_guidelines.md
    ├── scripts/
    │   ├── 00_common.py               shared paths, test sets and helpers (imported by the others)
    │   ├── 01_setup_yourmt3.py        YourMT3+ code at our pinned commit + 2 checkpoints  → yourmt3/
    │   ├── 02_download_data.py        the datasets, md5-checked                           → data/raw/
    │   ├── 03_make_splits.py          train / valid / test for every recording           → data/splits/
    │   ├── 04_prepare_labels.py       one note format, checked                            → data/processed/labels/
    │   ├── 05_transcribe.py           a model on a test set: MIDI, time, memory           → outputs/<run>/<test set>/
    │   ├── 06_score.py                COn / COnP / COnPOff and error types                → .../scores.csv
    │   ├── 07_prepare_training_data.py   our data in YourMT3+'s training format           → data/processed/yourmt3_train/
    │   ├── 08_train.py                LoRA / decoder-only (+ Gaussian loss) / full        → yourmt3/amt/logs/2024/g8_<variant>/, outputs/<variant>/
    │   ├── 09_unmerged_lora.py        05 with the LoRA adapters kept separate
    │   ├── 10_basic_pitch.py          Basic Pitch, an outside baseline (.venv-basicpitch) → outputs/basic_pitch/
    │   ├── 11_statistics.py           confidence intervals and paired tests              → outputs/final/*.csv
    │   ├── 12_postprocess.py          rules on the singing audio (all off by default)    → outputs/<run>_post/
    │   ├── 13_overlap.py              normal + half-piece-shifted run, away from borders → outputs/full_overlap/
    │   └── tests/                     pytest: scoring, labels, LoRA, Gaussian loss, helpers, statistics, splits, decoding, smoke test
    ├── tools/
    │   ├── run_experiments.py         groups of runs (05/10 + 06), with retry and resume
    │   ├── profile_decoding.py        time and memory of encoder vs decoding loop        → outputs/decoding/profile.csv
    │   ├── tune_postprocess.py        tunes 12 on valid, checks each rule on the test sets → outputs/postprocess/
    │   ├── edits_summary.py           edits per minute of audio, tests of the rules      → outputs/final/, outputs/postprocess/
    │   ├── piece_borders.py           errors at the 2.048 s piece borders                → outputs/error_analysis/
    │   ├── overlap_summary.py         normal vs shifted vs joined: COnP, missed notes    → outputs/error_analysis/overlap.md
    │   ├── korean_forgetting.py       start errors per model on CSD Korean vs English    → outputs/error_analysis/
    │   ├── gauss_comparison.py        Gaussian time loss vs decoder-only, paired tests    → outputs/fine_tuning/
    │   ├── error_examples.py          piano rolls per error type, vibrato and slides     → outputs/error_analysis/
    │   ├── error_figures.py           figures 26 and 27                                  → outputs/final/figures/
    │   ├── listening_clips.py         clips around chosen notes, with midi (not in git)  → outputs/listening/
    │   ├── count_programs.py          which instruments the models wrote
    │   ├── published_transcriptions.py  the 3 published ISMIR2014 systems, for 06       → outputs/published/
    │   ├── upload_weights.py, download_weights.py   our models on the Hugging Face Hub
    │   └── make_audio_examples.py     synthesized MIDI next to the singing               → outputs/audio_examples/
    ├── notebooks/                     figures from the results: 01 baseline, 02 overfit test,
    │                                  03 after the midterm, 04 fine-tuning, 05 final results,
    │                                  06 faster decoding, benchmark and statistics
    ├── outputs/
    │   ├── baseline/                  the official model on every test set; baseline_results.md, figures/
    │   ├── baseline_small/, bf16/, fp16/, batch1/, batch32/   baseline speed settings (notebook 03)
    │   ├── lora4/, lora16/, decoder/, full/   the fine-tuned models: training log, validation, test sets
    │   ├── full_*/, lora4_*/          speed settings of the fine-tuned models (notebook 04)
    │   ├── speed/                     the H2 speed runs of 9 Dec: KV cache, unmerged LoRA, CPU, INT8
    │   ├── decoding/                  singing-only / constrained decoding: speed and quality; decoding_results.md
    │   ├── basic_pitch/, published/   outside baselines: Basic Pitch; the published ISMIR2014 systems (scores only)
    │   ├── fine_tuning/               fine_tuning_results.md, figures/ (notebook 04)
    │   ├── final/                     figures 16-25 (notebooks 05, 06); statistics.csv, comparisons.csv (11)
    │   ├── audio_examples/            the MIDI of each model as WAV files
    │   └── overfit_test/              the pipeline check on 20 clips
    │
    │   ── not in git (created by the scripts, or private) ──
    ├── .venv/, .venv-basicpitch/      Python environments
    ├── yourmt3/                       YourMT3+ code and checkpoints (01); our trained models in amt/logs/2024/ (08)
    ├── data/                          raw/ (02), splits/ (03), processed/ (04, 07)
    └── archive/                       old plans and notes

Each folder `outputs/<run>/<test set>/` has `midi/`, `timing.csv`, `run_info.json` (settings, time, memory) and
`scores.csv` (one row per recording, and the last row is the average).

**Test sets** are named `<dataset>_<split>`:

| Name | Test set | What it tests |
|---|---|---|
| `n20emv2_test` | 1 | 18 songs by amateur singers never trained on |
| `csd_test2` | 2 | English songs 41-50, both keys (20): the training singer, new songs |
| `csd_test3` | 3 | Korean songs (98; kr039 excluded): a language never trained on |
| `tonas_test` | 4 | 72 flamenco recordings: a style and singers never trained on |
| `opencpop_test` | extra | Opencpop's 5 official test songs (206 clips), Mandarin pop |
| `ismir2014_test` | benchmark | ISMIR2014 (Molina et al. 2014): 38 melodies by untrained singers, 14 of them children |

Training data: CSD English songs 1-40 (80 recordings) and N20EMv2 train (123 songs), so 8.3 h in total.
Validation: N20EMv2 valid (16 songs).

**Dataset file names** in `data/raw/`:

| Dataset  | Example                                    | Meaning                                                                                                                                                                    |
| ---------- | -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CSD      | `csd/CSD/english/wav/en001a.wav`           | `en`/`kr` = language, `001` = song number, `a`/`b` = the two keys the song was sung in. `wav/`, `mid/` and `csv/` hold the same recording as audio, MIDI and a note table. |
| N20EMv2  | `n20emv2/data_sub1/1.19.c-5/vocals.wav`    | `data_sub1`–`10` are only download chunks. `1.19.c-5` is the song ID. `vocals.wav` is the voice we transcribe. `annotations.json` holds every song's notes and split.     |
| M4Singer | `m4singer/m4singer/Alto-1#newboy/0000.wav` | Voice type and singer, `#` song name, then numbered short clips                                                                                                            |
| Opencpop | `opencpop/wavs/2001000001.wav`             | `2001` = song number (2001–2100), `000001` = clip number. `transcriptions.txt` holds the notes of every clip, listed per phoneme; `train.txt`/`test.txt` give the official split |
| ISMIR2014 | `ismir2014/ATIC_DataBase_Singing/Audios/child1.wav` | `child`/`amale`/`afemale` = the singer group, then a number. `Groundtruth_And_SotaTranscriptions/child1.GroundTruth.txt` holds the notes (onset, offset, pitch with decimals); `.smstools/.melotranscript/.ryynanen.not` are the published systems' transcriptions |
| TONAS    | `tonas/TONAS/Deblas/01-D_AMairena.wav`     | Folder = flamenco style. `01` = recording number, `D`/`M1`/`M2` = style, then the singer. `.notes.Corrected` holds the notes (first line: the singer's tuning in cents), `.f0.Corrected` the pitch curve |

A pitch is a MIDI note number: 60 = middle C, +1 = one semitone, +12 = one octave.

## Project history

**The plan (proposal, 14 Nov 2026).** Fine-tune YourMT3+ with LoRA (rank 4 and 16, plus one full fine-tune) on
singing it has never seen (H1), then make it faster and lighter with FP16, INT8, batching and a smaller checkpoint
(H2), and fill a results matrix of 4 test sets and 7 model versions. The H2 goal was the fastest setting that stays
within 1 F1 point of our best model. The full plan is in [docs/proposal.pdf](docs/proposal.pdf).

**What changed since then:**

| Planned | What we did | Why |
|---|---|---|
| Overfit 20 clips before 17 Nov (go/no-go) | Done on 16 Nov: COnP 0.883 on the 20 clips, without pitch-shift augmentation | the pitch shift made the first run worse at pitch (0.649 COnP) |
| Whisper as the base model if fine-tuning failed by 24 Nov | Not needed: fine-tuning YourMT3+ worked | |
| LoRA rank 4 and 16, and a full fine-tune | Same, plus a **decoder-only** fine-tune (encoder frozen) | after the midterm, the feedback was that LoRA alone is too simple, and to focus on the decoder |
| Test set 4: ISMIR2014 | Test set 4 is TONAS (flamenco). ISMIR2014 became a 6th, public benchmark with 3 published systems to compare with | TONAS access came in time |
| 4 test sets | 6: N20EMv2, CSD English, CSD Korean, TONAS, Opencpop (Mandarin) and ISMIR2014, plus Basic Pitch as an outside baseline, confidence intervals and significance tests | Opencpop and TONAS access came in time |
| CSD Korean: all 50 songs | 98 recordings: kr039 is left out (both keys) | its labels are 0.25 s late |
| N20EMv2: number of recordings and split to confirm | It has an official split: 123 training, 16 validation and 18 test songs. The validation songs pick the best checkpoint | no choices made on a test set |
| GTSinger and M4Singer as extra data | Not used (M4Singer is downloaded, but not in the results) | |
| FP16 | float16 breaks the model (it writes almost no notes), so we use **bfloat16**: a third less memory, same scores | bfloat16 has the same range as 32-bit |
| INT8 | Done on the CPU: the model goes from 180 to 50 MB, COnP 0.788 → 0.779 | |
| Smaller checkpoint | Done (`baseline_small`): 25–35% faster and as good on tests 1–3 | |
| Not planned | KV cache on and off, merged against unmerged LoRA, singing-only and constrained decoding, skipping quiet pieces | to understand where the decoding time goes, and to make it faster for singing |
| H2 goal: within 1 F1 point of the best model | Met: the "fast" setting takes 0.79 s per minute of audio against 2.01 s, with COnP 0.791 against 0.787 | |
| Not planned: a change to the decoder (midterm feedback) | Gaussian time loss (soft targets on the time tokens), trained on 12 Dec as a decoder-only run: no overall gain (worse on CSD Korean and ISMIR2014, better on TONAS) | a negative result we report as it is |
| H1 expectation: gains on all test sets, most on the ones far from pop | Partly wrong: clear gains on English singing and on ISMIR2014, but Korean gets slightly worse (except decoder-only) and TONAS barely changes | the model learns the timing of our English training songs |

## Common problems

| Problem | Fix |
|---|---|
| `ffmpeg` or `py` not found | open a new terminal after installing |
| 01 fails with "Filename too long" | 01 already sets `core.longpaths`; if it still fails, turn on Windows long paths (`LongPathsEnabled`) |
| 01 says `yourmt3/` is at the wrong commit | run the `git checkout` command it prints |
| 02 stops with an md5 error | delete the file it names and run 02 again |
| `torch.cuda.is_available()` is `False` | reinstall torch with the `--index-url .../cu128` line from step 2 |

## Credits and licences

- **YourMT3+:** S. Chang, E. Benetos, H. Kirchhoff, S. Dixon, "YourMT3+: Multi-instrument music transcription with
  enhanced transformer architectures and cross-dataset stem augmentation", IEEE MLSP 2024.
  Code and checkpoints: https://huggingface.co/spaces/mimbres/YourMT3 (Apache-2.0).
- **ISMIR2014 benchmark:** E. Molina, A. M. Barbancho, L. J. Tardón, I. Barbancho, "Evaluation framework for
  automatic singing transcription", ISMIR 2014. Its adult recordings come from MTG-QBH (Salamon et al. 2013).
- **Basic Pitch:** R. Bittner et al., "A lightweight instrument-agnostic model for polyphonic note transcription and
  multipitch estimation", ICASSP 2022 (Apache-2.0).
- **LoRA:** E. Hu et al., "LoRA: Low-rank adaptation of large language models", ICLR 2022.
- **N20EMv2:** Gu et al., "Automatic Lyric Transcription and Automatic Music Transcription from Multimodal Singing",
  ACM TOMM 2024. [Zenodo](https://zenodo.org/records/10814703)
- **CSD:** Choi et al., "Children's Song Dataset for Singing Voice Research", ISMIR 2020 LBD.
  [Zenodo](https://zenodo.org/record/4916302)
- **mir_eval:** Raffel et al., ISMIR 2014. [GitHub](https://github.com/craffel/mir_eval)
- **Datasets** (not in this repository; each has its own licence):

  | Dataset | Licence |
  |---|---|
  | CSD, Children's Song Dataset | CC BY-NC-SA 4.0 |
  | N20EMv2 | CC BY-SA 4.0 |
  | TONAS | non-commercial research use (MTG, Universitat Pompeu Fabra) |
  | Opencpop | non-commercial, access by application |
  | M4Singer | access by application |
  | ISMIR2014 (Molina et al.) | CC BY-NC-ND 4.0: non-commercial, no redistribution |

  Git only has what our models wrote (MIDI, scores, synthesized audio), never the recordings themselves.
- **Our code:** MIT ([LICENSE](LICENSE)); how to cite it: [CITATION.cff](CITATION.cff).
