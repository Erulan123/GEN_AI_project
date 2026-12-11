# Audio examples

30 s clips for the presentation, made by `tools/make_audio_examples.py`. The notes are played as tones.
`original*.wav` contain the dataset's singing, so they are not in git: run the script to make them.

| Recording | Clip | Model | COnP F1 | COnPOff F1 | Delay against the singing |
|---|---|---|---|---|---|
| csd_test2 en045b | 1–31 s | baseline | 0.84 | 0.53 | +0 ms |
| csd_test2 en045b | 1–31 s | decoder | 0.93 | 0.86 | -12 ms |
| csd_test2 en045b | 1–31 s | full | 0.95 | 0.91 | -12 ms |
| n20emv2_test 1.19.a-17 | 9–39 s | baseline | 0.76 | 0.36 | -12 ms |
| n20emv2_test 1.19.a-17 | 9–39 s | decoder | 0.87 | 0.80 | -12 ms |
| n20emv2_test 1.19.a-17 | 9–39 s | full | 0.89 | 0.85 | -12 ms |

COnP and COnPOff are for the whole recording, not only the clip. The delay comes from the cross-correlation of the onset strengths of the singing and of the tones; under 50 ms means they line up.
