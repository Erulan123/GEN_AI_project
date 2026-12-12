# Vibrato and slides in split and wrong-pitch notes (full)

Made by `tools/error_examples.py`. Reference notes longer than 0.25 s with a pYIN pitch. Vibrato: the
sung pitch goes up and down 3.5-9.0 times per second by at least 0.3 semitone each way.
Slide: the first or last 80 ms are 0.75 semitone or more from the note's middle (scoop in, or fall off).
Compare each error row with the correct row of the same test set: a rate well above it means the error
comes with vibrato or slides more than other notes do.

| Test set | Notes | Count | Vibrato | Slide (in or out) | Slide in | Either |
|---|---|---|---|---|---|---|
| N20EMv2 | correct | 2857 | 6.5% | 35.6% | 26.8% | 37.0% |
| N20EMv2 | split | 53 | 11.3% | 60.4% | 45.3% | 60.4% |
| N20EMv2 | wrong_pitch | 379 | 11.3% | 55.4% | 45.4% | 57.5% |
| CSD English | correct | 1493 | 7.9% | 28.2% | 12.1% | 30.7% |
| CSD English | split | 25 | 24.0% | 60.0% | 20.0% | 60.0% |
| CSD English | wrong_pitch | 41 | 17.1% | 70.7% | 56.1% | 70.7% |
| CSD Korean | correct | 9194 | 1.7% | 28.1% | 4.4% | 28.3% |
| CSD Korean | split | 78 | 11.5% | 57.7% | 10.3% | 59.0% |
| CSD Korean | wrong_pitch | 168 | 7.1% | 45.8% | 20.2% | 46.4% |
| TONAS | correct | 302 | 17.5% | 27.2% | 20.9% | 38.4% |
| TONAS | split | 37 | 40.5% | 32.4% | 29.7% | 56.8% |
| TONAS | wrong_pitch | 169 | 32.5% | 32.5% | 23.1% | 52.7% |

## Wrong-pitch notes: who does the singer agree with?

The sung pitch is the pYIN median over the labelled note; it agrees with a pitch when it is within
half a semitone.

| Test set | Wrong-pitch notes | Sung = label (model wrong) | Sung = model (singer off the label) | Neither | No pYIN pitch |
|---|---|---|---|---|---|
| N20EMv2 | 576 | 42.4% | 43.1% | 14.4% | 0.2% |
| CSD English | 77 | 39.0% | 46.8% | 14.3% | 0.0% |
| CSD Korean | 233 | 46.4% | 43.3% | 10.3% | 0.0% |
| TONAS | 320 | 21.9% | 53.8% | 21.6% | 2.8% |
