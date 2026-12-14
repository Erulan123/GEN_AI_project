# Demo: one sung clip, three transcriptions

CSD English, song `en047b`, 21.0–40.5 s (31 labelled notes). A test song: no model saw it in training. Made by `tools/make_demo.py`.

## Files

| File | What it is |
|---|---|
| `0_singing.wav` | the original singing (CSD, CC BY-NC-SA 4.0) |
| `1_label.mid` / `.wav` | the human label |
| `2_baseline.mid` / `.wav` | YourMT3+ as released |
| `3_ours.mid` / `.wav` | our final system: full fine-tune (step 8000) with overlapping pieces |
| `*_side_by_side.wav` | stereo: the singing in the left ear, the transcription played as tones in the right |
| `all_three_tracks.mid` | the three transcriptions as three tracks, to open side by side in a MIDI editor |
| `piano_roll.png` | the three piano rolls one above the other, coloured by error type |

Listen to `1_label_side_by_side.wav`, then `2_baseline_…`, then `3_ours_…`: with headphones, the tones should follow the voice.

## Scores on this clip

| Version | Notes | COnP F1 | COnPOff F1 | Correct notes | Errors |
|---|---|---|---|---|---|
| Baseline YourMT3+ | 36 | 0.66 | 0.30 | 22 / 31 | 2 wrong pitch, 3 onset off, 5 split |
| Ours: full fine-tune + overlapping pieces | 32 | 0.92 | 0.83 | 28 / 31 | 2 onset off, 1 split |

On the whole song, COnP goes from 0.66 (baseline) to 0.90 (ours) and COnPOff from 0.37 to 0.84.
