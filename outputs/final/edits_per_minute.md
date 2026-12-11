# Corrections a user needs per minute of audio

Made by `tools/edits_summary.py` from the `edits` columns of `06_score.py`. One edit = one mouse action in a piano roll: wrong pitch, octave error, start off, merged (per sung note), missed, extra = 1 each; a sung note written as n pieces = n (delete n-1, stretch one); a note with a wrong pitch and a wrong start counts 2. "With lengths" adds one edit for each note with the right start and pitch whose end is off (COnPOff's tolerance). All edits of a test set / all its minutes; in brackets a 95% bootstrap interval over the recordings.

## 1. Edits per minute of audio, without the note lengths

| System | 1. N20EMv2 | 2. CSD English | 3. CSD Korean | 4. TONAS | Opencpop | ISMIR2014 |
|---|---|---|---|---|---|---|
| Basic Pitch | 97.0 (87.6-105.7) | 95.0 (84.6-104.3) | 73.5 (69.7-77.4) | 190.9 (182.7-199.2) | 80.9 (76.5-85.3) | 99.0 (89.5-108.9) |
| baseline | 29.3 (24.6-33.9) | 36.4 (29.9-43.6) | 25.8 (23.1-28.5) | 132.9 (125.5-140.4) | 53.5 (49.4-57.7) | 44.3 (38.9-49.5) |
| LoRA rank 4 | 21.6 (18.0-25.4) | 29.2 (22.9-37.5) | 27.1 (24.8-29.4) | 129.5 (122.4-136.7) | 46.5 (42.8-50.4) | 35.7 (30.6-40.6) |
| LoRA rank 16 | 21.1 (17.7-24.9) | 28.9 (22.0-38.2) | 28.6 (26.3-30.9) | 128.6 (121.6-135.7) | 50.5 (46.8-54.5) | 34.5 (29.4-39.4) |
| decoder only | 21.8 (18.2-25.6) | 31.9 (25.0-40.3) | 24.6 (22.2-27.1) | 127.8 (121.0-134.9) | 47.4 (43.7-51.4) | 35.7 (31.4-39.8) |
| full fine-tune | 18.9 (15.8-22.3) | 26.9 (20.6-35.6) | 27.7 (25.2-30.2) | 123.9 (117.0-130.9) | 49.5 (45.7-53.5) | 32.8 (28.3-37.3) |

## 2. Edits per minute of audio, with the note lengths

| System | 1. N20EMv2 | 2. CSD English | 3. CSD Korean | 4. TONAS | Opencpop | ISMIR2014 |
|---|---|---|---|---|---|---|
| Basic Pitch | 102.6 (94.3-109.8) | 107.3 (98.4-115.1) | 87.9 (84.3-91.6) | 196.2 (188.0-204.6) | 103.6 (99.1-108.1) | 109.4 (99.9-119.2) |
| baseline | 54.2 (42.8-64.9) | 61.3 (52.1-71.0) | 39.4 (36.5-42.4) | 140.8 (133.7-148.1) | 86.1 (81.1-91.2) | 70.4 (62.5-77.8) |
| LoRA rank 4 | 24.9 (21.0-29.1) | 41.6 (33.9-51.4) | 42.9 (40.0-46.0) | 134.0 (127.3-141.0) | 69.4 (65.2-73.7) | 49.4 (43.5-55.2) |
| LoRA rank 16 | 24.3 (20.5-28.3) | 40.4 (32.1-51.2) | 43.6 (40.7-46.6) | 133.3 (126.6-140.2) | 74.5 (70.1-79.0) | 48.3 (42.2-54.1) |
| decoder only | 26.5 (22.2-30.9) | 46.0 (37.8-56.0) | 42.8 (39.9-45.8) | 133.4 (126.8-140.2) | 75.7 (70.9-80.4) | 52.1 (46.5-57.4) |
| full fine-tune | 22.2 (18.8-25.8) | 38.2 (29.7-49.6) | 42.3 (39.3-45.4) | 129.3 (122.6-136.0) | 68.5 (64.3-72.8) | 46.2 (40.6-51.7) |

## 3. Edits per sung (reference) note

| System | 1. N20EMv2 | 2. CSD English | 3. CSD Korean | 4. TONAS | Opencpop | ISMIR2014 |
|---|---|---|---|---|---|---|
| Basic Pitch | 1.211 | 0.912 | 0.703 | 1.316 | 0.573 | 0.885 |
| baseline | 0.365 | 0.350 | 0.247 | 0.916 | 0.379 | 0.396 |
| LoRA rank 4 | 0.269 | 0.280 | 0.259 | 0.892 | 0.329 | 0.319 |
| LoRA rank 16 | 0.264 | 0.277 | 0.274 | 0.886 | 0.358 | 0.308 |
| decoder only | 0.272 | 0.306 | 0.236 | 0.881 | 0.336 | 0.319 |
| full fine-tune | 0.236 | 0.259 | 0.265 | 0.854 | 0.351 | 0.293 |

## 4. Where the full fine-tune's edits go (share of its edits, lengths left out)

| Test set | Edits | wrong_pitch | octave_error | onset_off | merged | missed | extra | split |
|---|---|---|---|---|---|---|---|---|
| 1. N20EMv2 | 1301 | 44% | 0% | 13% | 21% | 10% | 3% | 10% |
| 2. CSD English | 741 | 10% | 0% | 52% | 22% | 8% | 0% | 7% |
| 3. CSD Korean | 4090 | 6% | 0% | 59% | 20% | 10% | 0% | 4% |
| 4. TONAS | 2547 | 13% | 0% | 7% | 63% | 14% | 0% | 3% |
| Opencpop | 799 | 4% | 0% | 48% | 35% | 5% | 0% | 7% |
| ISMIR2014 | 631 | 46% | 0% | 23% | 13% | 8% | 2% | 8% |
