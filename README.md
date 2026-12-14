# Vocal-to-MIDI: fine-tuning YourMT3+ on singing

[![CI](https://github.com/Erulan123/GEN_AI_project/actions/workflows/ci.yml/badge.svg)](https://github.com/Erulan123/GEN_AI_project/actions/workflows/ci.yml)

MSGAI 2026 course project, Group 8: Elise Høimyr, Jue Wang and Erulan Ibraimov.

This project transcribes a recording of one singing voice into a MIDI file that can be edited in any music software. We
adapt [YourMT3+](https://huggingface.co/spaces/mimbres/YourMT3), an open model for general music transcription, to
singing, and study how to make its inference faster.

> **Main result:** on amateur singers (N20EMv2), the note-level F1 score (COnP) increases from 0.722 to **0.836**. We
> estimate that this reduces the corrections left for the user from 29 to **17 per minute of audio**. A separate fast
> configuration is **2.5 times faster** than the official one, with almost the same quality.

![The same passage before and after fine-tuning](outputs/fine_tuning/figures/13_n20emv2_example.png)

*One passage of N20EMv2 before and after fine-tuning (one pass, without overlap). Blue: human labels. Orange: model. This
recording improved more than the average.*

## 1. Overview

Songwriters often find a melody by singing it, then enter the notes by hand. Estimating the pitch of a voice is a
well-studied problem. Deciding where each note starts (**onset**) and ends (**offset**) is harder, because singers slide
between notes, use vibrato and repeat notes without a pause.

We study two questions:

1. **Adaptation:** does fine-tuning on a few hours of singing improve YourMT3+, and which part of the model should be
   trained?
2. **Inference:** can transcription be accelerated while staying within 0.01 F1 of the official configuration?

Our main contributions:

- **Fine-tuning:** a comparison of five variants, from low-rank adapters (LoRA) to the whole model, including a Gaussian
  loss that tolerates small timing errors.
- **Error analysis:** YourMT3+ reads audio in segments of 2.048 s and misses many notes that start just before a segment
  boundary, even after fine-tuning.
- **Overlapping segments:** we transcribe each recording twice with shifted boundaries and join the results. This
  recovers most of these notes without training.
- **Inference acceleration:** a study of batch size, precision, KV cache and decoding options.
- **Evaluation:** six test sets in four languages, with significance tests.

## 2. Models and datasets

YourMT3+ is an encoder-decoder Transformer with 47 million weights. The **encoder** reads a spectrogram of the audio and
the **decoder** generates the notes as a sequence of tokens. The names below are also the folder names in `outputs/`.

| Model | Trained part |
|---|---|
| `baseline` | none, YourMT3+ as released |
| `lora4`, `lora16` | LoRA adapters of rank 4 or 16, the original weights stay frozen |
| `decoder` | the decoder |
| `decoder_gauss` | the decoder, with the Gaussian loss on time tokens |
| `full` | the whole model |
| `full_overlap` | same weights as `full`, with overlapping segments: **the final system** |

We train on 8.3 hours of English singing: 80 recordings from CSD and 123 from N20EMv2. The test sets are:

| Test set | Singers | Recordings | Minutes | Compared with the training data |
|---|---|---:|---:|---|
| N20EMv2 | amateurs, English | 18 | 69 | new songs (only two), singers probably also in training |
| CSD English | one professional, English | 20 | 28 | new songs (ten, each in two keys), same singer |
| ISMIR2014 | untrained adults and children | 38 | 19 | new singers, public benchmark |
| CSD Korean | the same professional, Korean | 98 | 148 | new language, same singer |
| Opencpop | one professional, Mandarin | 206 | 16 | new language and singer, short phrases from five songs |
| TONAS | flamenco singers, Spanish | 72 | 21 | new style, language and singers |

ISMIR2014 is therefore our best test for new voices. We excluded one Korean song (two recordings) because its labels are
0.25 s late.

## 3. Results

The main metric is **COnP F1**: a predicted note is correct if its pitch is right and its onset is within 50 ms of the
label. The **estimated corrections** are counted from the transcription errors. They were not measured with users.

### Final system against the baseline

| Test set | COnP: baseline → final | *p* | Estimated corrections per minute |
|---|---|---:|---|
| N20EMv2 | 0.722 → **0.836** | < 0.001 | 29.3 → 16.8 |
| ISMIR2014 | 0.707 → **0.810** | < 0.001 | 44.3 → 29.3 |
| CSD English | 0.734 → 0.807 | 0.051 | 36.4 → 24.4 |
| TONAS | 0.292 → 0.334 | 0.059 | 132.9 → 123.5 |
| Opencpop | 0.691 → 0.702 | 1.0 | 53.5 → 47.9 |
| CSD Korean | 0.826 → 0.803 | 0.48 | 25.8 → 25.7 |

**Bold: statistically significant** (COnP, paired Wilcoxon test with Holm correction, *p* < 0.05). Only N20EMv2 and
ISMIR2014 reach this level. CSD English and TONAS are just above it, so we do not claim an improvement there.

### Fine-tuning strategies

| Trained part | Trained weights | Training time | COnP on N20EMv2 | COnP on CSD Korean |
|---|---:|---:|---:|---:|
| None (baseline) | 0 | – | 0.722 | 0.826 |
| LoRA, rank 4 | 0.3 M | 71 min | 0.789 | 0.808 |
| LoRA, rank 16 | 1.2 M | 71 min | 0.791 | 0.797 |
| Decoder | 26 M | 56 min | 0.780 | **0.830** |
| Decoder, Gaussian loss | 26 M | 51 min | 0.779 | 0.814 |
| Whole model | 47 M | 91 min | **0.809** | 0.796 |

All rows use one pass, and bold marks the best value. Training the whole model gives the best English results, while LoRA
rank 4 achieves most of the gain with about 160 times fewer trained weights. The decoder-only model is the only one that
does not lose quality on Korean.

### Notes missed at segment boundaries

![Notes that start just before a segment boundary are often missed](outputs/final/figures/26_missed_at_piece_borders.png)

Among the notes that start less than 50 ms before a boundary and continue after it, the fine-tuned model misses 26.6%.
With overlapping segments, this drops to **1.6%**. Over all test sets, the number of missed notes decreases from 1,050 to
656, out of 31,220.

### Speed, memory and quality

The fastest and the most accurate configurations are different. All rows use the fully fine-tuned model on an RTX 5080.

| Configuration | Passes | Time per minute of audio | GPU memory | COnP on N20EMv2 |
|---|---:|---:|---:|---:|
| Official (32-bit, batch 8) | 1 | 2.01 s | 1.5 GB | 0.809 |
| **Fastest:** fast configuration | 1 | **0.79 s** | 6.9 GB | 0.808 |
| **Most accurate:** official + overlap (final system) | 2 | not measured | 1.5 GB | **0.836** |
| Compromise: fast + overlap | 2 | 1.75 s\* | 6.9 GB | 0.834 |

The fast configuration uses 16-bit weights, batches of 64, only the singing channel, constrained decoding and silence
skipping. Its COnP stays within 0.004 of the official configuration on every test set. Time and memory were measured on
CSD English, and the one-pass times are averages of three runs.

\* Separate measurement, in which one official pass took 2.19 s. The time to join the two passes is not included.

### Comparison with other systems

On ISMIR2014, the final system reaches 0.810 COnP, against 0.707 for the baseline, 0.573 for the best of three published
systems and 0.524 for [Basic Pitch](https://github.com/spotify/basic-pitch). The published systems date from 2014 or
earlier, and Basic Pitch is not specialized in singing. We did not test a recent singing model, so this is not a
state-of-the-art claim.

### More figures

These figures show the models with one pass, so they do not include the final system.

<details>
<summary>All models on all test sets, with 95% confidence intervals</summary>

![COnP of the models with confidence intervals](outputs/final/figures/24_quality_with_intervals.png)

</details>

<details>
<summary>Comparison on the ISMIR2014 benchmark</summary>

![Comparison on the ISMIR2014 benchmark](outputs/final/figures/25_ismir2014_benchmark.png)

</details>

<details>
<summary>Estimated corrections per minute</summary>

![Estimated corrections per minute of audio](outputs/final/figures/27_edits_per_minute.png)

</details>

### What did not help

- **Gaussian loss:** compared with the normal loss, COnP is higher on TONAS (+0.019) but lower on CSD Korean (−0.015) and
  ISMIR2014 (−0.022). All three differences are significant.
- **Post-processing rules:** splitting, joining or moving notes creates about as many errors as it corrects. Deleting
  very short notes helps, but by less than 0.005. Correcting pitches with a pitch tracker costs 0.032 on TONAS.
- **Decoding only the singing channel:** about 1.4 times faster on a CPU, but no gain on the GPU.
- **INT8 on a CPU:** hardly faster, but the model shrinks from 180 to 50 MB for a loss of 0.009 COnP.

## 4. How it works

```
   recordings + labels                         YourMT3+ (baseline)
           │                                             │
           ▼                                             │
   one note format, split into                           │
   training / validation / test                          │
           │                                             │
           ├── training set ───► fine-tuning ◄───────────┤
           │                           │                 │
           │                           ▼                 ▼
           │                   fine-tuned models      baseline
           │                           │                 │
           │                           ▼                 ▼
           └── test sets ───────► pass 1: normal segments
                                  pass 2: segments shifted by 1.024 s
                                           │
                                           ▼
                                  join the passes ──► MIDI ──► scores and error types
```

- **Training** lasts 10,000 steps. Every 2,000 steps, the model is evaluated on 16 validation recordings from N20EMv2,
  and the best checkpoint is kept. The test sets are never used to choose a checkpoint.
- **Overlap:** a note comes from the first pass, unless it starts less than 0.512 s from a boundary of that pass. In that
  case, it comes from the second pass. All models except `full_overlap` are evaluated with pass 1 only.

## 5. Repository structure

```
GEN_AI_project/
├── scripts/                        # The pipeline, numbered in order
│   ├── 00_common.py                # Paths and shared functions
│   ├── 01_setup_yourmt3.py         # Downloads YourMT3+ and its weights
│   ├── 02_download_data.py         # Downloads and checks the datasets
│   ├── 03_make_splits.py           # Training, validation and test splits
│   ├── 04_prepare_labels.py        # Converts all labels to one note format
│   ├── 05_transcribe.py            # Audio to MIDI
│   ├── 06_score.py                 # Compares the MIDI with the labels
│   ├── 07_prepare_training_data.py # Converts the data for training
│   ├── 08_train.py                 # Fine-tuning
│   ├── 09_unmerged_lora.py         # Speed test with separate LoRA weights
│   ├── 10_basic_pitch.py           # Runs Basic Pitch for comparison
│   ├── 11_statistics.py            # Confidence intervals and significance tests
│   ├── 12_postprocess.py           # Post-processing rules
│   ├── 13_overlap.py               # Joins the two passes
│   └── tests/                      # Automatic tests
├── tools/                          # Additional analyses, not needed for the main results
├── notebooks/                      # Figures with comments
├── outputs/                        # MIDI files, scores and figures
├── data/                           # Recordings and labels (created locally)
├── yourmt3/                        # YourMT3+ code and all weights (created locally)
├── requirements.txt                # Direct dependencies
└── requirements-lock.txt           # Exact versions of our Windows environment
```

Each model has a folder `outputs/<model>/<test set>/` with the MIDI files in `midi/` and the scores in `scores.csv`.

| Topic | Where to look |
|---|---|
| Baseline, pipeline check on 20 clips | notebooks [01](notebooks/01_baseline_figures.ipynb), [02](notebooks/02_overfit_test_figures.ipynb) |
| Fine-tuning, all models together | notebooks [03](notebooks/03_fine_tuning_figures.ipynb), [05](notebooks/05_complete_results_together.ipynb) |
| Speed and memory | notebook [04](notebooks/04_speed.ipynb) |
| Confidence intervals, ISMIR2014 | notebook [06](notebooks/06_improvements.ipynb) |
| Scores of the final system | [outputs/full_overlap](outputs/full_overlap) |
| Errors at segment boundaries | [piece_borders_overlap.csv](outputs/error_analysis/piece_borders_overlap.csv) |
| Loss of quality on Korean | [korean_forgetting.csv](outputs/error_analysis/korean_forgetting.csv) |
| Examples of each error type | [outputs/error_analysis/examples](outputs/error_analysis/examples) |
| Audio examples (one pass) | [outputs/audio_examples](outputs/audio_examples) |

The notebooks are saved with their figures, so they can be read on GitHub without running anything.

## 6. Installation

Requirements: Python 3.11, Git with git-lfs, ffmpeg and an NVIDIA GPU. Training the whole model needs about 12 GB of GPU
memory, LoRA about 9 GB.

```bash
git lfs install      # once per computer
git clone https://github.com/Erulan123/GEN_AI_project.git
cd GEN_AI_project

# Windows (Git Bash)
py -3.11 -m venv .venv
source .venv/Scripts/activate

# Linux
# python3.11 -m venv .venv
# source .venv/bin/activate

python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-lock.txt      # on Linux: requirements.txt
```

Check the installation with the fast tests (about 15 seconds, no GPU or data needed):

```bash
python -m pytest -m "not slow and not gpu and not data"
```

## 7. Reproducing the results

Run all commands from the repository root with the virtual environment active, in Git Bash or a Linux shell.

### Without a GPU or the datasets

The transcriptions and scores are included. This command recomputes the confidence intervals and significance tests of
the one-pass models in `outputs/final/`:

```bash
python scripts/11_statistics.py
```

### Full pipeline

> The commands below overwrite our files in `outputs/`. Use `git diff` to compare your results with ours, and
> `git restore outputs` to get ours back.

**1. Model and data** (download of about 14 GB). CSD, N20EMv2 and ISMIR2014 are downloaded automatically. TONAS and
Opencpop must be obtained from their authors and placed here before running the scripts:

- TONAS: the folder `TONAS` in `data/raw/tonas/`
- Opencpop: `opencpop_segments.zip` in `data/raw/opencpop/`, then `export OPENCPOP_PASSWORD=<password>` with the password
  from the authors

```bash
python scripts/01_setup_yourmt3.py
python scripts/02_download_data.py
python scripts/03_make_splits.py
python scripts/04_prepare_labels.py
```

Script 02 reports missing datasets as "not found" and continues. This is also expected for M4Singer, which we do not use.

**2. Baseline.** Remove `tonas_test` and `opencpop_test` from the list if you do not have these datasets.

```bash
TESTS="n20emv2_test csd_test2 csd_test3 ismir2014_test tonas_test opencpop_test"

for t in $TESTS; do
  python scripts/05_transcribe.py --test-set $t
  python scripts/06_score.py --test-set $t
done
```

`csd_test2` is CSD English and `csd_test3` is CSD Korean.

**3. Fine-tuning.** Our trained weights are not in this repository, so this step is needed for the next ones.

```bash
python scripts/07_prepare_training_data.py
python scripts/08_train.py --variant full      # or lora4, lora16, decoder, decoder_gauss
```

**4. Final system:** two passes, then join and score.

```bash
for t in $TESTS; do
  python scripts/05_transcribe.py --test-set $t --checkpoint g8_full@best.ckpt --run-name full
  python scripts/05_transcribe.py --test-set $t --checkpoint g8_full@best.ckpt --run-name full_shift --shift 1.024
done

python scripts/13_overlap.py --test-sets $TESTS

for t in $TESTS; do
  python scripts/06_score.py --test-set $t --run full              # one pass
  python scripts/06_score.py --test-set $t --run full_overlap      # final system
done
```

For another variant, replace `full` in the checkpoint and run names, for example `g8_lora4@best.ckpt` and `lora4`.

**5. Fast configuration** (one pass, the setting of the speed table):

```bash
python scripts/05_transcribe.py --test-set csd_test2 --checkpoint g8_full@best.ckpt --run-name decoding/full_fast \
  --precision bf16 --batch-size 64 --singing-only --constrain --skip-silence 40
python scripts/06_score.py --test-set csd_test2 --run decoding/full_fast
```

**6. Basic Pitch** (optional) needs its own environment, because it depends on TensorFlow:

```bash
py -3.11 -m venv .venv-basicpitch              # on Linux: python3.11, and bin/ instead of Scripts/ below
.venv-basicpitch/Scripts/python.exe -m pip install basic-pitch==0.4.0
python tools/run_experiments.py --group basic_pitch     # skips test sets that already have scores
```

Scores computed from the same MIDI files should be identical. A new training run gives slightly different weights and
scores, and timings depend on the hardware.

## 8. Limitations

- **Languages and styles:** the training data is only in English. Without overlap, the fully fine-tuned model is
  significantly worse than the baseline on Korean (0.796 against 0.826), and there is no significant gain on Mandarin.
  Flamenco remains difficult for all models.
- **Small test sets:** N20EMv2 has two test songs and CSD English ten. Recordings of the same song are not independent,
  so the *p*-values may be optimistic. We also found the boundary errors on the test sets, so the overlap method should
  be confirmed on new data.
- **Single training runs:** each variant was trained once, so small differences may be due to chance. LoRA also uses a
  different optimizer and learning rate.
- **Labels:** in 43 to 54% of the wrong pitches, depending on the test set, a pitch tracker agrees with the model and not
  with the label. Some of these errors may come from singers who deviate from the written note.
- **No user study:** we did not measure how long real corrections take.
- **Scope:** the system expects one voice without accompaniment and does not run in real time.
- **Missing result files:** the *p*-values of the final system, the fast + overlap runs, and the fast runs on test sets
  other than CSD English come from additional experiments that are not included in this repository.

## 9. Credits and licences

- **Model and training code:** YourMT3+ by Chang, Benetos, Kirchhoff and Dixon (2024), Apache-2.0. The data preparation,
  evaluation, error analysis, Gaussian loss, overlap method and decoding changes are our own work.
- **Other tools:** [Basic Pitch](https://github.com/spotify/basic-pitch) for comparison and
  [mir_eval](https://github.com/craffel/mir_eval) for scoring.
- **Our code:** MIT, see [LICENSE](LICENSE). To cite it, see [CITATION.cff](CITATION.cff).
- **Use of AI:** the code was written with help from Claude Code (Anthropic). The git history shows who changed what.

The recordings are not in this repository, because several licences do not allow sharing them:

| Dataset | Licence |
|---|---|
| [CSD](https://zenodo.org/records/4785016) (Choi et al. 2020) | CC BY-NC-SA 4.0 |
| [N20EMv2](https://zenodo.org/records/10814703) (Gu et al. 2024) | CC BY-SA 4.0 |
| ISMIR2014 (Molina et al. 2014) | CC BY-NC-ND 4.0 |
| TONAS (Mora et al. 2010) | non-commercial research |
| Opencpop (Wang et al. 2022) | non-commercial, on request |
