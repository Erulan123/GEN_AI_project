# MSGAI Group 8: to-do until the deadline

## How to read this list:

- Ticked items are done and checked in the repo.
- 🔴 Must do: the grade depends on it.
- 🟠 Should do if there is time.
- 🟢 Nice to have: drop these first.

The file names in the old plan changed: scoring and error counting are now both in `scripts/06_score.py`, and the scoring tests are in `scripts/tests/test_scoring.py`.

## Time budget

Each of us has about 2 full days (\~16 h) before the presentation on Tue 15 Dec. That covers the 🔴 items and little else, so 🟠 items happen only if someone finishes early, and 🟢 items are dropped.

| Person | Tasks                                                                                                                                                                                     | Hours |
| ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- |
| Elise  | get the audio (1 h), post-processing script with the split rule (5 h), onset snapping (2 h), tuning on valid and scoring (2 h), report: error fixes and evaluation (4 h), rehearsal (2 h) | 16    |
| Jue    | Gaussian time loss (6 h), summary figure (3 h), report: introduction, datasets, Gaussian loss, code attribution (5 h), rehearsal (2 h)                                                    | 16    |
| Erulan | merging the branches (1 h), Gaussian loss training run and scoring (2 h), post-processing on all test sets (1 h), report: fine-tuning and speed (5 h), slides (5 h), rehearsal (2 h)      | 16    |

Key dates:

1. Thu 10 – Fri 11 Dec: Elise gets the audio and starts the post-processing, Jue starts the Gaussian loss, and Erulan merges the two branches and drafts the H1 and H2 report sections.
2. Sat 12 Dec, evening: the Gaussian loss training starts, or we drop it. The split rule works on N20EMv2 valid.
3. Sun 13 Dec: all results are in. (The post-processing on the test sets is already done, by Elise on 10 Dec, so Erulan can skip it.) Everyone writes their report part.
4. Mon 14 Dec: report finished, slides done, rehearsal.
5. Tue 15 Dec: presentation, and report hand-in.

## Datasets

We fine-tune on 8.3 h of singing (CSD English songs 1–40 plus N20EMv2 train) and test on 6 sets the official model never trained on, including the public ISMIR2014 benchmark (added on the improved branch). That covers the "4 or more datasets" criterion with room to spare.

| Test set                     | Recordings          | What it tests                                                             |
| ---------------------------- | ------------------- | ------------------------------------------------------------------------- |
| 1. N20EMv2 test              | 18 songs            | amateur singers                                                           |
| 2. CSD English (songs 41–50) | 20                  | new songs, same singer as training                                        |
| 3. CSD Korean                | 98 (kr039 left out) | a language never trained on                                               |
| 4. TONAS                     | 72                  | flamenco, a style never trained on                                        |
| Opencpop (extra)             | 5 songs, 206 clips  | Mandarin pop                                                              |
| ISMIR2014 (benchmark)        | 38 melodies         | untrained singers, 14 of them children; published systems to compare with |

- [x] CSD downloaded and split. kr039 is left out because its labels are 0.25 s late.
- [x] N20EMv2 added: training, validation (it picks the best checkpoint) and test set 1.
- [x] TONAS added as test set 4.
- [x] Opencpop unlocked and scored on its 5 official test songs.
- [x] Train/test split decided and written in the README.
- [x] ISMIR2014 added as a benchmark test set, with the 3 published systems that come with it, scored by our 06 (improved branch).
- [x] Basic Pitch (Spotify) added as an outside baseline. It is below the YourMT3+ baseline on all 6 test sets (improved branch).
- [x] 🟠 Write one sentence in the report confirming that N20EMv2 is not in YourMT3+'s own training data. Check the dataset list in the YourMT3+ paper (\~15 min).

## Fine-tuning (H1)

This part is done. We trained the official model further on our 8.3 h of singing in four ways, which differ in how many weights change. The full fine-tune is best on English singing (COnP 0.809 on N20EMv2, against 0.722 for the baseline). The decoder-only model removes most split notes, and it is the only one that doesn't get worse on Korean.

| Variant        | Weights trained | What it means                                              |
| -------------- | --------------- | ---------------------------------------------------------- |
| LoRA rank 4    | 0.29 M          | small add-on matrices in the attention layers              |
| LoRA rank 16   | 1.2 M           | the same, larger                                           |
| Decoder only   | 26 M            | encoder frozen, only the part that writes the notes learns |
| Full fine-tune | 47 M            | everything learns                                          |

- [x] Training script 08 with all four variants, best checkpoint chosen on N20EMv2 valid.
- [x] All four trained and scored on the 5 test sets.
- [x] Comparison written up with figures 10–15 (`outputs/fine_tuning/fine_tuning_results.md`, notebook 04). This was Jue's task, and Erulan already did it.
- [x] 🟠 Jue: find out why Korean gets worse after fine-tuning. Note starts more than 50 ms off go from 12.6% to 15.8% with the full fine-tune. In the report, link it to forgetting from the post-training lecture and lab: the model loses part of what it knew while learning the new data. Decoder-only, with the encoder frozen, is the only variant that doesn't forget (\~30 min, no listening needed). Done (`tools/korean_forgetting.py`, `outputs/error_analysis/korean_forgetting.md`, point 3 of `fine_tuning_results.md`): fine-tuning moves every CSD note start about 10 ms earlier. That fixes English (baseline +15 ms late → +3 ms) but makes Korean early (0 → −10 ms; early starts 5.5% → 11.5%). It doesn't depend on note length, legato or pitch jump. Decoder-only moves Korean starts only −2 ms; LoRA, with adapters in the encoder, moves them as much as full. So *which* weights change matters more than how many. The report link to lecture 8 is still to write.

## Fixing each error type

This is the main part still to do. Fine-tuning has already removed most split notes and notes written on the wrong instrument. The other error types get a rule in one post-processing file. It runs on the full fine-tune's MIDI files, so it needs no GPU.

Share of reference notes, baseline → full fine-tune (from `06_score.py`):

| Error                          | N20EMv2      | CSD English  | TONAS        | Fix                                | Priority |
| ------------------------------ | ------------ | ------------ | ------------ | ---------------------------------- | -------- |
| Note start more than 50 ms off | 5.6 → 3.0%   | 18.7 → 13.4% | 9.9 → 5.6%   | onset snapping, Gaussian time loss (both tried, no overall gain) | 🔴 / 🟠   |
| Two notes merged into one      | 6.3 → 4.9%   | 6.3 → 5.8%   | 45.6 → 54.1% | split rule                         | 🔴       |
| Wrong pitch                    | 12.4 → 10.5% | 2.9 → 2.7%   | 13.0 → 10.7% | pYIN check                         | 🟠        |
| Missed note                    | 2.5 → 2.3%   | 2.0 → 2.0%   | 13.8 → 12.0% | mostly fixed by fine-tuning        | 🟢        |
| One note split in two          | 4.2 → 1.1%   | 2.5 → 0.9%   | 4.2 → 1.3%   | mostly fixed by fine-tuning        | 🟢        |
| Fake note                      | 0.7 → 0.7%   | 0.1 → 0.1%   | 0.1 → 0.2%   | delete rule                        | 🟢        |

There are no octave errors (0.0% everywhere), so they need no rule.

### Shared setup

- [x] Example figures already exist for wrong onsets, wrong pitch and merged notes (figures 5a–5c and 8).
- [ ] 🔴 Elise: deal with the repo
- [x] 🔴 Elise: create `scripts/10_postprocess.py` (\~3 h). Done as `scripts/12_postprocess.py`, because 10 (`10_basic_pitch.py`) and 11 (`11_statistics.py`) were taken. It reads the MIDI from `outputs/<run>/<test set>/midi/`, computes the pYIN pitch curve and the onset-strength curve once per song, and saves them, because pYIN is slow. It writes the new MIDI to `outputs/<run>_post/`, so `06_score.py --run full_post` scores it without changes.
  - [x] Make the new file. Like 05 and 06, it takes a run name and a test set.
  - [x] For each song, open two things: the model's MIDI file and the singing audio. The audio is in `data/raw/` once scripts 01–04 have run.
  - [x] From the audio, compute two curves, once per song. The pitch curve (`librosa.pyin`) says which note is sung at each moment. The onset-strength curve (`librosa.onset.onset_strength`) says how strongly a new sound starts at each moment. Save both to a file, so the next run doesn't redo them.
  - [x] Pass the notes through the rules (split rule, onset snapping), each with an on/off switch.
  - [x] Save the corrected notes as a new MIDI file with the same name in `outputs/<run>_post/<test set>/midi/`. Write them as program 65 (singing), because 06 only counts singing notes.
- [x] 🔴 Elise: tune each rule's thresholds on N20EMv2 valid (`outputs/full/valid/step8000/`), never on a test set, the same way Erulan picked checkpoints.
  - [x] Use the 16 validation songs of N20EMv2. The model's MIDI for them is already in `outputs/full/valid/step8000/n20emv2_valid/midi/`.
  - [x] For each rule, try a few values of its setting, for example a snapping window of 30, 50 and 80 ms.
  - [x] Score each try with 06, and keep the value with the best COnP.
  - [x] Write the chosen values into the script, so the test sets use them unchanged.
- [x] 🔴 Elise: switch on one rule at a time and run `06_score.py` after each, to check that it doesn't create new errors (\~2 h).
  - [x] Run the script with only the split rule on, and score it with 06 on every test set.
  - [x] Do the same with only onset snapping on, then with both.
  - [x] Compare the error counts in each `scores.csv` with the full fine-tune without post-processing. The error a rule targets should go down, and the others shouldn't go up.
  - [x] If a rule makes another error type go up, change its setting or drop the rule, and say so in the report.
  - Result (all 6 test sets, `outputs/postprocess/rule_check.md`): onset snapping raises `onset_off` on 5 of 6 sets, and the split rule raises `split` on all 6, by about as much as it lowers `merged`. **Both rules are dropped** (team decision, 11 Dec): `12_postprocess.py` now changes nothing by default, and the report presents both as negative results. Details in `docs/postprocess_changes.md`.
- [x] 🟢 Jue: look at 3–4 piano-roll examples per error type and write down the cause (\~3 h). The existing figures are enough for the report. Done (`tools/error_examples.py`, `outputs/error_analysis/error_examples.md`, figures in `outputs/error_analysis/examples/`). Late starts: the label starts a note when the voice leaves the previous pitch, the model when it arrives. Wrong pitch: short notes inside glides; the sung pitch matches the model, not the label, in 43–54%. Merged: repeated notes on the same pitch, and glides. Missed: notes just before a piece border. Fake: slivers at piece borders and passing pitches in slides.

### Note starts off (largest error on CSD English)

- [x] Average onset shift measured with the timing-shift check in `06_score.py`. It is within ±0.02 s on every test set, for the baseline, decoder-only and full models. So the notes are not all late by the same amount, and one global offset won't help: each note has to be moved on its own.
- [x] 🟠 Elise: onset snapping. Move each note start to the strongest onset-strength peak within a small window, for example ±80 ms (\~2 h, it reuses the split rule's onset curve). Done, negative result: the onset-strength peak comes about 26 ms after the sung onset, so snapping makes onsets worse. Dropped.
- [x] 🟢 Elise: count how many onset errors fall near the border of a 2.048 s piece (\~2 h). If many do, the model's cutting into pieces is a cause, and that goes in the report. Done (`tools/piece_borders.py`, `outputs/error_analysis/piece_borders.md`, figure 26): onset errors are *not* more common near a border (ratio ≤ 1 on 5 of 6 sets). But sung notes that start < 50 ms before a border are **missed 24–27% of the time** (all models), against 3% inside one piece: about 22% of all missed notes.
- [x] 🔴 Jue + Erulan: Gaussian time loss, so a note 10 ms off is punished less than one 500 ms off. Jue writes a lean version in Python, soft targets on the time tokens only (\~4 h, substeps below), and Erulan trains it as a decoder-only run (\~2 h with scoring). **Only if the training can start by Sat 12 Dec.** It is the decoder change the tutor asked for, and the fix closest to the course: it changes the decoder's cross-entropy training loss. If it's dropped, the decoder-only fine-tune is our decoder work in the report.
  - [x] Read the loss in YourMT3+: `amt/src/model/ymt3.py`, `forward()`, lines 453–457. It is a plain `CrossEntropyLoss` with one-hot targets (15 min).
  - [x] Find the time tokens: 206 "shift" tokens, one per 10 ms, with ids next to each other. Their id range comes from the codec's `event_type_range("shift")` in `utils/event_codec.py` (15 min).
  - [x] In `08_train.py`, write `gaussian_targets(labels, sigma)`. Each shift-token label becomes a small Gaussian over the neighbouring shift ids (sigma = 2 steps = 20 ms, summing to 1). Every other label stays one-hot, and padding stays ignored (\~1 h).
  - [x] Swap the loss without editing YourMT3+'s files: wrap `YourMT3.forward` so the loss is −sum(target × log\_softmax(logits)), the same way script 05 swaps in its own decoding loop for `--no-kv-cache`. Add `--variant decoder_gauss`: decoder-only plus the new loss (\~1 h).
  - [x] Test it: with a very small sigma, the new loss must equal the old one on a batch. Then run `08_train.py --variant decoder_gauss --quick` (32 steps) (\~1 h). Done: Jue's code merged into `08_train.py` (`--variant decoder_gauss`) on 12 Dec, 8 tests in `tests/test_gaussian_loss.py` pass; the `--quick` run was done by Erulan on 12 Dec before the real run.
  - [x] Erulan: train it (\~1 h), run 05 and 06 on the 5 test sets (\~20 min), and compare onset errors, COn and COnP with decoder-only. Done 12 Dec: Erulan trained it (51 min, best checkpoint step 6,000, valid COnP 0.710 against 0.712 for decoder-only); Jue ran CSD English, CSD Korean and ISMIR2014, and Elise ran all 6 test sets with the checkpoint in `yourmt3/amt/logs/2024/g8_decoder_gauss/checkpoints/best.ckpt` (sha256 9344…f939) → `outputs/decoder_gauss/`. Compared by `tools/gauss_comparison.py` → `outputs/fine_tuning/gaussian_loss_results.md`, written up as point 8 of `fine_tuning_results.md` and in the README. **No overall gain:** COnP equal on N20EMv2 (0.780 → 0.779), CSD English (0.762 → 0.756) and Opencpop, worse on CSD Korean (0.830 → 0.814, p_holm 0.004) and ISMIR2014 (0.755 → 0.733, p_holm 0.019), better on TONAS (0.307 → 0.325, p_holm 0.036, equal to the full fine-tune). It makes precise starts less precise (within 20 ms on N20EMv2: 82.8 → 75.5%), and the CSD English late starts it was aimed at are 50–100 ms off, too far for σ = 20 ms.

### Merged notes (largest error on TONAS)

- [x] Cause found: the model merges short flamenco ornaments into one long note (figure 8). Fine-tuning makes this worse, 45.6% → 54.1%, because the pop training songs have long, steady notes.
- [x] 🔴 Elise: split rule (\~4 h). Cut a note where the loudness dips, a strong onset appears inside it, or the pYIN pitch moves by a semitone or more and stays there. The pitch test matters for flamenco, where ornaments change pitch without a new attack. Done, negative result: the dip and pitch cues lowered COnP on valid; the onset cue trades merged notes for split notes on every test set (TONAS: merged −10 of 1,614). Dropped.

### Wrong pitch

- [x] 🟢 Elise: pYIN check (\~3 h). When the median pYIN pitch over a note disagrees with the note's pitch, use the pYIN pitch. Done, negative result: tuned on valid (override at ≥ 1 semitone, tuning taken out: COnP 0.7352 → 0.7374), but on the test sets it helps only on CSD Korean (+0.001) and ISMIR2014 (+0.008, n.s.), lowers CSD English (−0.003) and makes octave jumps on TONAS (−0.032). The model's pitch is more often right than pYIN's on every test set (`outputs/postprocess/pitch_agreement.md`). Off.

On N20EMv2 most wrong pitches are probably amateurs singing off the written note. pYIN follows the singer, so it can't fix those. Judge this rule on CSD, and report the N20EMv2 result as it is.

### Missed notes

- [x] Cause checked in the MIDI files: the baseline writes 1–5% of its notes as other instruments (4.9% on TONAS), and the scorer only counts singing. The full fine-tune writes 0–0.8%, so fine-tuning already fixed most of this. That makes constrained decoding low value now.
- [x] Constrained decoding tried anyway (`--constrain`, improved branch): it changes nothing, because the models never write singing as the "choir" program it blocks (0 of 137,270 notes). It's reported as a negative result.
- [x] 🟢 Elise: count every predicted note as singing before scoring (\~30 min). It does the same as constrained decoding without touching the decoder. Check that fake notes don't rise. Done (`12_postprocess.py --other-programs`), negative result: fake notes rise (baseline: +235 on CSD Korean, +30 on CSD English) and missed notes barely move (−6 at most). Off.

### Split notes

- [x] Mostly fixed by fine-tuning, and the decoder alone learns it: on N20EMv2, 4.2% → 1.4% with decoder-only and 1.1% with full.
- [x] 🟢 Elise: merge rule for the rest (\~1 h). Join neighbours with the same pitch and a gap under about 30 ms. Real repeated notes exist, so check that merged errors don't rise. Done, negative result: merged errors rise at every gap tried, even 10 ms (valid: merged 264 → 690), also with an "only without a new attack" test. COnP lower on all 6 test sets (significant on 4). Off.

### Fake notes

- [x] 🟢 Elise: delete notes that are very short, very quiet or have no pYIN pitch (\~1 h). Cheap once the pYIN curve exists. Done: tuned on valid (< 50 ms, or less than half voiced: 0.7352 → 0.7368; loudness never helped). The length test alone needs no audio and raises COnP on all 6 test sets (significant on 5, +0.001 to +0.004), but it mostly turns short wrong-pitch notes into missed ones, so the edits per minute barely drop (−0.04 to −0.31). **Off until the team decides** (switch: `--delete --delete-voiced 0`); listening clips from valid in `outputs/listening/2_delete_short/`.

### Vibrato and slides

- [x] 🟢 Jue: while looking at the piano rolls, note which split and wrong-pitch notes come from vibrato or slides. There is no separate count for these. Done, with a count over all notes (`outputs/error_analysis/vibrato_slides_full.md`): split and wrong-pitch notes have a slide about twice as often as correct notes on N20EMv2 and CSD (e.g. CSD English 60–71% against 28%). Vibrato goes with split notes, most on TONAS (41% against 18%).

## Speed and memory (H2)

This part is done. The fastest setting is now singing-only decoding with bfloat16 at batch 64: 0.89 s per minute of audio against 2.15 s for the official setting, 2.4 times faster with the same quality (COnP 0.791 against 0.787). On the CPU, INT8 makes the model 3.6 times smaller (180 → 50 MB) for a small loss (COnP −0.009).

- [x] KV cache checked: it is on in YourMT3+, and it was measured on and off. Off, it changes nothing on the GPU at batch 8, and it is 53% slower at batch 32 and 3.4 times slower on the CPU.
- [x] FP32, FP16 and bfloat16 measured. FP16 breaks the model (almost no notes), and bfloat16 saves a third of the memory.
- [x] INT8 measured on the CPU (Jue: `--precision int8` in `05_transcribe.py`).
- [x] Batch 8 against batch 32, the small model, and merged against unmerged LoRA (unmerged is 28% slower).
- [x] Singing-only decoding (`--singing-only`, improved branch): the decoder only runs the singing channel instead of all 13. Same notes, a 13 times smaller KV cache, 1.5 times faster on the CPU. This is our own inference-time change on the decoder.
- [x] Skipping quiet pieces (`--skip-silence`) and profiling where the time goes (encoder against decoding loop).
- [x] 🟢 Elise: time the post-processing per minute of audio, because pYIN is slow (\~30 min). It adds to the inference cost, so it belongs in the speed table. Done: the audio curves take 9.81 s and the rules 0.0014 s per minute of audio on one CPU core (CSD English). Not in the speed table, since the rules are dropped; it's in the README's post-processing section.

## Evaluation

The scores and results tables exist for every model and setting. What's left is adding the post-processing results to them, and one score that sums up how much a user has to fix by hand.

- [x] COn, COnP and COnPOff (precision, recall, F1) and the count of each error type, in `06_score.py`.
- [x] Results tables per test set for the baseline, the 4 fine-tunes and the speed settings (README, `fine_tuning_results.md`, notebook 05).
- [x] 95% confidence intervals and paired Wilcoxon tests (Holm-corrected) for every comparison (`11_statistics.py`, improved branch). The fine-tunes are significantly better on ISMIR2014, but not on CSD English (20 songs, p = 0.12).
- [x] Comparison with Basic Pitch and the 3 published systems on ISMIR2014: the full fine-tune is best on all three scores (COnP 0.780, against 0.573 for the best published system).
- [x] 🔴 Elise: add rows for the post-processed models (baseline + post-processing, full fine-tune + post-processing) on every test set (\~1 h). Done for the full fine-tune with each rule (README "Post-processing" table, notebook 05 section 5). No baseline rows: with both rules dropped, post-processing changes nothing.
- [x] 🟢 Elise: "corrections needed per minute of audio" score (\~3 h). Give each error type a weight, meaning how many edits it takes to fix by hand, and add it as a column in `06_score.py`'s CSV. Explain the weights in the report. It puts every fix into one number that matches the project goal: fewer notes for the user to correct. Done: `edits_per_minute` and `edits_per_minute_with_lengths` columns in every `scores.csv` (all runs scored again, the other columns unchanged), table with 95% intervals in `outputs/final/edits_per_minute.md`, figure 27. Full fine-tune vs baseline: N20EMv2 18.9 vs 29.3, CSD English 26.9 vs 36.4, ISMIR2014 32.8 vs 44.3, CSD Korean 27.7 vs 25.8.

## Link to the course

Most of the project sits on a lecture, but the post-processing rules sit on none. Checked against all uploaded slides (lectures 1–11 and the overview). Lecture 12 (agentic AI) wasn't uploaded. Lectures 1–3, 9 and 10 (diffusion, VAE, flow matching, context engineering, positional embedding) don't touch our project.

| Part of our project                               | Where it is in the course                                                                                                                                                                  | Link                                 |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ |
| Fine-tuning on singing (LoRA, decoder-only, full) | Lecture 4: SFT is next-token cross-entropy, starting from the previous phase's weights. The SFT lab uses LoRA.                                                                             | strong                               |
| Why decoder-only works                            | Lecture 5: encoder–decoder transformer, cross-attention, autoregressive decoder with an END token                                                                                          | strong                               |
| Korean gets worse after fine-tuning               | Lecture 8: forgetting. Its slide "LoRA learns less and forgets less" matches our numbers: on Korean, LoRA rank 4 loses 0.018 COnP, the full fine-tune 0.030, and decoder-only gains 0.004. | strong, costs nothing                |
| Gaussian time loss                                | Lecture 4: turns the one-hot cross-entropy target into a soft one                                                                                                                          | our own change to a course objective |
| DPO on our own errors (option)                    | Lecture 6: DPO, and the RLHF lab                                                                                                                                                           | strong                               |
| KV cache on and off                               | Lecture 11: prefill and decode, KV cache                                                                                                                                                   | strong                               |
| Singing-only decoding                             | Lecture 11: the KV cache per token; decoding one channel instead of 13 makes it 13 times smaller                                                                                           | strong, already done                 |
| bfloat16, INT8, batch size                        | Project guidelines and grid (quantization, caching). bfloat16 is in the KV cache lab; quantization is not in the slides.                                                                   | medium                               |
| Constrained decoding (negative result)            | Lecture 5: the output layer gives a score per token; we mask the tokens singing can't need                                                                                                 | medium                               |
| Best-of-N with a verifier (dropped)               | Lecture 7                                                                                                                                                                                  | strong, but too costly now           |
| Split rule, onset snapping, pYIN check            | none                                                                                                                                                                                       | none                                 |

## Grading grid

We already reach the top band for evaluation. For difficulty, the improved branch adds our own inference-time improvement (singing-only decoding, 2.4 times faster with the same quality), so the missing piece for 9–10 is one adaptation of our own with a measured gain. These bands are our own estimate, not the tutor's.

| Criterion                   | Where we stand                                                                                                                                                                                                                                                   | What moves it up                                                                                                                                                    |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Novelty                     | probably 7–8: a tool tailored to songwriters, and the tutor called the idea novel                                                                                                                                                                                | say clearly in the report who it is for and what is new (an error analysis specific to singing)                                                                     |
| Difficulty of adaptation    | between 7–8 and 9–10: model adaptation (4 fine-tuning variants), explicit inference optimization (bfloat16, INT8, KV cache, batch size, merged LoRA), and our own inference-time improvement (singing-only decoding)                                             | 9–10 needs a novel adaptation with solid gains: the Gaussian time loss (or DPO) with a measured gain. Post-processing would add a quality improvement at inference. |
| Extensiveness of evaluation | 9–10: 6 test sets including the public ISMIR2014 benchmark, 5 model variants, an outside baseline (Basic Pitch), 3 published systems, COn/COnP/COnPOff with precision, recall and F1, error types, speed and memory, confidence intervals and significance tests | nothing new: keep the full benchmark table                                                                                                                          |
| Report and code             | the code is at 9–10 level (README, reproducible scripts, 41 automatic tests, CI on every push)                                                                                                                                                                   | the report isn't written yet                                                                                                                                        |

Decision for today: do one of these two, not both.

| Option                                                                                          | Course link                     | Rough cost             | Risk                                                               |
| ----------------------------------------------------------------------------------------------- | ------------------------------- | ---------------------- | ------------------------------------------------------------------ |
| Gaussian time loss                                                                              | Lecture 4, cross-entropy target | \~6 h code + \~2 h run | low: a small change to the loss, aimed at the largest error on CSD |
| DPO: the label is the preferred answer, the model's own wrong transcription is the rejected one | Lecture 6 DPO slides, RLHF lab  | \~10–12 h code + run   | higher: new training loss and pairs to build, gain unknown         |

With 2 days each, the Gaussian time loss is the safer choice. If it brings no gain, report that honestly: the adaptation still counts, but "solid gains" is what separates 9–10 from 7–8.

Outcome (12 Dec): the Gaussian time loss was chosen and trained. It brings no overall gain (worse on CSD Korean and ISMIR2014, better on TONAS, equal elsewhere; point 8 of `fine_tuning_results.md`), so it goes in the report as a negative result with its explanation.

## Report and presentation

Nothing for the report is written yet, and it is 65% of the grade. The slides are 15%. The figures, the audio examples and the record of which code is ours already exist in the repo, so most of the material is ready.

Course rules: the report is **7–8 pages in the ICML 2025 template**, has a link to the repo, and **must include one summary figure** of the approach. The presentation is 20 minutes. The report is graded together with an interview about the project.

- [x] Figures 1–21 for results, errors, fine-tuning and speed (notebooks 01–05).
- [x] Audio examples: 30 s clips of the baseline, decoder-only and full models for one CSD and one N20EMv2 song (`outputs/audio_examples/`). The original singing has to be made locally with `tools/make_audio_examples.py`.
- [x] Which code is ours and which comes from YourMT3+ or AI: written in the README ("What we changed from YourMT3+").
- [ ] 🔴 Erulan: merge main and improved on Fri 11 Dec, or push the merged version without AI comments that Elise prepared (improved already contains everything in main). After that, all new work goes on the merged branch, including the Gaussian loss and the post-processing, so nothing clashes.
- [ ] 🔴 Jue: the summary figure (pipeline: singing → YourMT3+ encoder/decoder → fine-tuning variants → post-processing → MIDI). The guidelines warn it takes time, so start it early.
- [ ] 🔴 Elise and Jue: report section per error type: cause, fix, result. Elise writes the post-processing rules and Jue the Gaussian loss (\~2 h each). Fill it in as the results come in.
- [ ] 🔴 Report sections for datasets, fine-tuning (H1) and speed (H2). These can be written now from `fine_tuning_results.md` and `baseline_results.md`. Erulan writes fine-tuning and speed, and Jue the introduction and datasets.
- [ ] 🔴 Jue: copy the code-attribution table from the README into the report (\~30 min).
- [ ] 🔴 Erulan: slides for 20 min, using figures 16–21 and the audio examples. Each person checks the slides on their own part.
- [ ] 🟢 Jue: put a 10–15 s audio clip next to its piano roll on one slide (\~1 h).
- [ ] 🔴 Everyone: rehearse, including questions about other people's slides. Everyone must also be able to explain the whole project for the interview.
