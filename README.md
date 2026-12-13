# Vocal-to-MIDI: fine-tuning YourMT3+ on singing

[![CI](https://github.com/Erulan123/GEN_AI_project/actions/workflows/ci.yml/badge.svg)](https://github.com/Erulan123/GEN_AI_project/actions/workflows/ci.yml)

MSGAI 2026 course project, Group 8: Elise Høimyr, Jue Wang and Erulan Ibraimov.

You sing a melody, and the model writes the notes as a MIDI file that you can open and edit in any music software. We
started from [YourMT3+](https://huggingface.co/spaces/mimbres/YourMT3), an open model that transcribes all kinds of
music, and made it better and faster on singing.

> **Main result:** on amateur singers, a user has to fix **17 notes per minute of audio instead of 29**. The score goes
> from 0.722 to **0.836** (1 is perfect). All our transcriptions and scores are in `outputs/`, so you can look at the
> results without running anything.

![The same passage before and after training](outputs/fine_tuning/figures/13_n20emv2_example.png)

*The same passage before and after training. Blue is what a person labelled, orange is what the model wrote.*

## 1. Overview

Finding the pitch of a voice is easy, any tuner can do it. The hard part is deciding where each note starts and stops:
singers slide between notes, use vibrato, and often repeat a note without a clear break. This is why even good models
leave a lot of mistakes to fix by hand.

The project is for songwriters and producers who want to sing an idea and edit it right away. The input is one voice
without instruments. The output is a list of notes, each with a pitch, a start and an end.

We asked two questions:

1. Can we make YourMT3+ better at singing, and which part of the model should we train?
2. Can we make it faster without losing quality?

## 2. What we did

- **Fine-tuning:** we trained the model on 8.3 hours of English singing and compared four ways of doing it, from small
  add-ons (LoRA) to training the whole model.
- **Overlapping pieces:** the model reads the audio in pieces of about 2 seconds and often misses notes next to a cut.
  We transcribe every song twice with the cuts in different places, then keep the best part of each.
- **Faster transcription:** smaller numbers (16-bit), more pieces at once and skipping silence make it 2.5 times faster.
- **Wide testing:** six test sets in four languages, from children to flamenco singers, with significance tests and a
  comparison with four other systems.
- **Practical score:** besides the usual scores, we count how many corrections a user would need per minute of audio.

## 3. Models and datasets

### The model we start from

YourMT3+ works like a language model, except that it writes notes instead of words. It has two parts: the **encoder**
listens to the audio, and the **decoder** writes the notes one by one. We chose it for three reasons:

- It's open, and small enough to train on one gaming GPU (47 million weights).
- It can already transcribe singing, which most open models can't.
- It has seen very little singing. Only 2 of its 10 training datasets contain it, and both are pop songs with
  instruments. So there was room to improve.

### The models we compare


| Model             | What it is                                                                 | Why we included it                                |
| ------------------- | ---------------------------------------------------------------------------- | --------------------------------------------------- |
| `baseline`        | YourMT3+ as released                                                       | the score to beat                                 |
| `lora4`, `lora16` | the model stays frozen, we only train small add-ons (LoRA) of rank 4 or 16 | do a few weights already help?                    |
| `decoder`         | only the decoder is trained                                                | is it enough to change how the notes are written? |
| `decoder_gauss`   | same, with a training loss that forgives small timing errors               | to get more precise note starts                   |
| `full`            | the whole model is trained                                                 | the most it can learn from our data               |
| `full_overlap`    | `full` with overlapping pieces                                             | **our final system**                              |

These are also the folder names in `outputs/`. To compare with other systems, we also run
[Basic Pitch](https://github.com/spotify/basic-pitch) (by Spotify) and score three published systems on ISMIR2014.

### The datasets

We train on 8.3 hours of English singing: 80 recordings from CSD and 123 from N20EMv2. Each test set then checks
something the model hasn't seen in training:


| Test set    | Who is singing                   | Recordings | Minutes | What is new for the model                             |
| ------------- | ---------------------------------- | ------------ | --------- | ------------------------------------------------------- |
| N20EMv2     | amateurs, in English             | 18         | 69      | the songs and the singers                             |
| CSD English | a professional, in English       | 20         | 28      | the songs (same singer as in training)                |
| CSD Korean  | the same professional, in Korean | 98         | 148     | the language                                          |
| Opencpop    | a professional, in Mandarin      | 206        | 16      | the language and the singer                           |
| TONAS       | flamenco singers                 | 72         | 21      | the style and the singers                             |
| ISMIR2014   | untrained adults and children    | 38         | 19      | the singers, some of them children (public benchmark) |

Every dataset writes its notes differently, so we convert them all to one format and check them. That's how we found a
Korean song with labels that are 0.25 s late, and left it out.

## 4. Results

The main score is **COnP**: a note is correct if it has the right pitch and starts within 50 ms of the right moment.
"Ours" is the fully fine-tuned model with overlapping pieces. Bold means that the improvement is statistically
significant.


| Test set    | Who is singing                   | COnP: original → ours | Corrections per minute: original → ours |
| ------------- | ---------------------------------- | ------------------------ | ------------------------------------------ |
| N20EMv2     | amateurs, in English             | 0.722 → **0.836**     | 29.3 → **16.8**                         |
| CSD English | a professional, in English       | 0.734 → **0.807**     | 36.4 → **24.4**                         |
| ISMIR2014   | untrained adults and children    | 0.707 → **0.810**     | 44.3 → **29.3**                         |
| TONAS       | flamenco singers                 | 0.292 → **0.334**     | 132.9 → **123.5**                       |
| Opencpop    | pop in Mandarin                  | 0.691 → 0.702         | 53.5 → 47.9                             |
| CSD Korean  | the same professional, in Korean | 0.826 → 0.803         | 25.8 → 25.7                             |

### Which part of the model should we train?


| What we train                                     | Trained weights | Training time | COnP on N20EMv2 |
| --------------------------------------------------- | ----------------- | --------------- | ----------------- |
| Nothing (original model)                          | 0               | –            | 0.722           |
| LoRA, rank 4                                      | 0.3 M           | 71 min        | 0.789           |
| LoRA, rank 16                                     | 1.2 M           | 71 min        | 0.791           |
| Only the decoder (the part that writes the notes) | 26 M            | 56 min        | 0.780           |
| The whole model                                   | 47 M            | 91 min        | **0.809**       |

Training the whole model works best. But LoRA rank 4 gets most of the gain with 160 times fewer trained weights.

### Why do overlapping pieces help?

About one in four notes that start just before a cut goes missing, and training doesn't fix it:

![Notes that start just before a cut are often missed](outputs/final/figures/26_missed_at_piece_borders.png)

With overlapping pieces, this drops from 26.6% to **1.6%**. Over all test sets, the model misses 656 notes instead of
1,050 (out of 31,220). It needs no extra training.

### How fast is it?


| Setting (RTX 5080) | Time per minute of audio | GPU memory | COnP on CSD English |
| -------------------- | -------------------------- | ------------ | --------------------- |
| Original           | 2.01 s                   | 1.5 GB     | 0.787               |
| Fast               | **0.79 s**               | 6.9 GB     | 0.791               |

Both rows use our fine-tuned model with one pass. Even two fast passes take less time than one original pass.

### More plots (click to open)

<details>
<summary>Corrections per minute, before and after training</summary>

This shows the effect of training alone, without overlapping pieces.

![Corrections per minute of audio, before and after training](outputs/final/figures/27_edits_per_minute.png)

</details>

<details>
<summary>Comparison with other systems on the ISMIR2014 benchmark</summary>

We scored all systems with the same script. The plot shows our model with one pass (0.780). With overlapping pieces it
reaches 0.810. The three published systems are from 2014 or earlier, and Basic Pitch is made for any instrument, not
only for the voice.

![Comparison on the ISMIR2014 benchmark](outputs/final/figures/25_ismir2014_benchmark.png)

</details>

<details>
<summary>All models on all test sets</summary>

One pass each, with 95% confidence intervals.

![Scores of all models with confidence intervals](outputs/final/figures/24_quality_with_intervals.png)

</details>

### What didn't work

- **A training loss that forgives small timing errors:** better on flamenco, worse on two other test sets.
- **Moving note starts to the nearest loud attack:** note starts got worse on five of the six test sets.
- **Splitting or joining notes with rules:** every fix created new mistakes.
- **Correcting the pitch with a pitch tracker:** it made flamenco a lot worse.
- **Computing only the singing part of the output:** 1.3 to 1.5 times faster on a CPU, but no gain on a GPU.

## 5. How it works

```
   recordings + labels                         YourMT3+ (original model)
   (6 datasets)                                          │
           │                                             │
           ▼                                             │
   one note format, split into                           │
   training / validation / test                          │
           │                                             │
           ├── training songs ──► fine-tuning ◄──────────┤
           │                           │                 │
           │                           ▼                 ▼
           │                      our models      original model
           │                           │                 │
           │                           ▼                 ▼
           └── test songs ──────► transcribe ──► notes (MIDI)
                                                         │
                         two passes joined (our models)  │
                                                         ▼
                                       compare with the labels: scores,
                                       error types, corrections per minute
```

- Every 2,000 training steps, we test the model on 16 N20EMv2 songs kept apart for this, and keep the best version. The
  test sets are never used to choose a model.
- For the overlapping pieces, the second pass moves all cuts by one second. For each note, we keep the version where its
  start is far from a cut.

## 6. Repository structure

```
GEN_AI_project/
├── scripts/                        # The whole pipeline, numbered in order
│   ├── 00_common.py                # Paths and small functions used everywhere
│   ├── 01_setup_yourmt3.py         # Downloads the original model
│   ├── 02_download_data.py         # Downloads the datasets
│   ├── 03_make_splits.py           # Chooses training, validation and test songs
│   ├── 04_prepare_labels.py        # Puts all labels in one note format
│   ├── 05_transcribe.py            # Audio in, MIDI out
│   ├── 06_score.py                 # Compares the MIDI with the labels
│   ├── 07_prepare_training_data.py # Converts the data for training
│   ├── 08_train.py                 # Fine-tunes the model
│   ├── 09_unmerged_lora.py         # Speed test for LoRA
│   ├── 10_basic_pitch.py           # Runs Basic Pitch, to compare
│   ├── 11_statistics.py            # Confidence intervals and significance tests
│   ├── 12_postprocess.py           # The correction rules that didn't help
│   ├── 13_overlap.py               # Joins the two passes
│   └── tests/                      # Automatic tests
├── tools/                          # Extra analyses
├── notebooks/                      # Figures with comments
├── outputs/                        # Results of every model
├── data/                           # Recordings and labels (not on GitHub)
├── yourmt3/                        # Original and trained models (not on GitHub)
└── requirements-lock.txt           # Exact package versions
```

- **`scripts/`** is the pipeline. Section 8 shows how to run it. The first line of each script says what it does.
- **`tools/`** has the extra analyses, for example the errors next to a cut, the Korean results and the speed. You don't
  need them to get the main results.
- **`notebooks/`** has the figures of each stage with short comments: the original model (01), a first training test on
  20 clips (02), the first speed tests (03), fine-tuning (04), the final results (05), and the speed study and benchmark
  (06).
- **`outputs/`** has one folder per model, with one folder per test set inside: the MIDI files in `midi/`, the scores in
  `scores.csv` and the computing time in `timing.csv`. The final tables and figures are in `outputs/final/`.
- **`data/`** has the recordings and their labels. It's not on GitHub because of the licences. Scripts 02 to 04 create it.
- **`yourmt3/`** has the YourMT3+ code, the original model and our trained models. It's too large for GitHub. Scripts 01
  and 08 create it.

Where to look first:


| Topic                          | File                                                                          |
| -------------------------------- | ------------------------------------------------------------------------------- |
| Main results, with all figures | [05_final_results.ipynb](notebooks/05_final_results.ipynb)                    |
| Speed study and benchmark      | [06_improvements.ipynb](notebooks/06_improvements.ipynb)                      |
| Overlapping pieces             | [piece_borders_overlap.csv](outputs/error_analysis/piece_borders_overlap.csv) |
| Why Korean got worse           | [korean_forgetting.csv](outputs/error_analysis/korean_forgetting.csv)         |
| Examples of each type of error | [examples](outputs/error_analysis/examples)                                   |
| Sound examples                 | [audio_examples](outputs/audio_examples)                                      |

YourMT3+ gives us the model and its training code. Everything in `scripts/`, `tools/` and `notebooks/` is our own work.

## 7. Installation

You need Python 3.11, Git with git-lfs, ffmpeg and an NVIDIA GPU (12 GB of memory to train the whole model).

```bash
git clone https://github.com/Erulan123/GEN_AI_project.git
cd GEN_AI_project

py -3.11 -m venv .venv
source .venv/Scripts/activate       # Windows, in Git Bash
# python3.11 -m venv .venv && source .venv/bin/activate      # Linux

python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-lock.txt               # on Linux: requirements.txt
```

To check the installation (about 15 seconds):

```bash
python -m pytest -m "not slow and not gpu and not data"
```

## 8. Running the pipeline

Run everything from the repository root, with the virtual environment active.

**Get the model and the data** (about 14 GB):

```bash
python scripts/01_setup_yourmt3.py
python scripts/02_download_data.py
python scripts/03_make_splits.py
python scripts/04_prepare_labels.py
```

Two datasets need permission from their authors. The others download by themselves.

- **TONAS:** put the `TONAS` folder in `data/raw/tonas/`.
- **Opencpop:** put `opencpop_segments.zip` in `data/raw/opencpop/`, then run
  `OPENCPOP_PASSWORD=<password> python scripts/02_download_data.py --dataset opencpop` with the password from your
  access email.

If you don't have them, leave `tonas_test` and `opencpop_test` out of the list below, and give script 13 your test sets
with `--test-sets`.

**Test the original model:**

```bash
TESTS="n20emv2_test csd_test2 csd_test3 tonas_test opencpop_test ismir2014_test"

for t in $TESTS; do
  python scripts/05_transcribe.py --test-set $t
  python scripts/06_score.py --test-set $t
done
```

**Train:**

```bash
python scripts/07_prepare_training_data.py
python scripts/08_train.py --variant full      # or lora4, lora16, decoder, decoder_gauss
```

**Transcribe twice, join and score:**

```bash
for t in $TESTS; do
  python scripts/05_transcribe.py --test-set $t --checkpoint g8_full@best.ckpt --run-name full
  python scripts/05_transcribe.py --test-set $t --checkpoint g8_full@best.ckpt --run-name full_shift --shift 1.024
done

python scripts/13_overlap.py

for t in $TESTS; do
  python scripts/06_score.py --test-set $t --run full              # one pass
  python scripts/06_score.py --test-set $t --run full_overlap      # two passes joined
done
```

**Fast setting:** add these options to script 05:

```bash
--precision bf16 --batch-size 64 --singing-only --constrain --skip-silence 40
```

The scores are saved in `outputs/<model>/<test set>/scores.csv`.

## 9. Known limitations

- **Flamenco is still hard.** The model writes many fast, short notes as one long note.
- **It got slightly worse at Korean.** We trained on English only, and the model now starts Korean notes about 10 ms too
  early. Training only the decoder avoids this (0.830, against 0.826 for the original).
- **Some "mistakes" are not the model's fault.** In about half of the wrong pitches, the singer was off the written note
  and the model wrote what they really sang.
- **We trained each model only once**, so small differences between them can be luck.
- **We didn't test with real users.** The corrections per minute are counted from the errors.
- **It isn't made for live use.** The second pass needs to hear what comes after a cut.

## 10. Credits and licences

- **Model:** YourMT3+, by Chang, Benetos, Kirchhoff and Dixon (2024), Apache-2.0.
- **Other tools:** [Basic Pitch](https://github.com/spotify/basic-pitch) to compare, and
  [mir_eval](https://github.com/craffel/mir_eval) to score.
- **Our code:** MIT, see [LICENSE](LICENSE). To cite it, see [CITATION.cff](CITATION.cff).
- **Use of AI:** the code was written with help from Claude Code (Anthropic). The git history shows who changed what.

The recordings are not in this repository, because several licences don't allow sharing them:


| Dataset                                                         | Licence                    |
| ----------------------------------------------------------------- | ---------------------------- |
| [CSD](https://zenodo.org/record/4916302) (Choi et al. 2020)     | CC BY-NC-SA 4.0            |
| [N20EMv2](https://zenodo.org/records/10814703) (Gu et al. 2024) | CC BY-SA 4.0               |
| ISMIR2014 (Molina et al. 2014)                                  | CC BY-NC-ND 4.0            |
| TONAS (Mora et al. 2010)                                        | non-commercial research    |
| Opencpop (Wang et al. 2022)                                     | non-commercial, on request |
