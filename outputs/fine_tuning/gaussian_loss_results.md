# Gaussian time loss against decoder-only

Made by `tools/gauss_comparison.py`. Both models are decoder-only fine-tunes (encoder frozen) from the same
official checkpoint, trained with the same data, steps, lr and checkpoint choice; `decoder_gauss` uses the
Gaussian time loss (σ = 2 steps = 20 ms on the 206 shift tokens) instead of the one-hot cross-entropy.
Mean over recordings; p is the paired Wilcoxon test per recording, Holm-corrected over the test sets of each
metric (as in `11_statistics.py`). **Bold**: significant after Holm (p_holm < 0.05).

## COn F1 (start within 50 ms, pitch not checked)

| Test set | n | Decoder only | Gaussian loss | Difference | p | p (Holm) |
|---|---|---|---|---|---|---|
| N20EMv2 | 18 | 0.908 | 0.905 | -0.003 | 0.4951 | 1.0000 |
| CSD English | 20 | 0.794 | 0.788 | -0.006 | 0.8983 | 1.0000 |
| CSD Korean | 98 | 0.850 | 0.833 | **-0.017** | 0.0001 | 0.0008 |
| TONAS | 72 | 0.518 | 0.549 | **+0.031** | 0.0001 | 0.0003 |
| Opencpop | 206 | 0.767 | 0.762 | -0.005 | 0.9634 | 1.0000 |
| ISMIR2014 | 38 | 0.909 | 0.882 | **-0.027** | 0.0009 | 0.0035 |

## COnP F1 (start and pitch)

| Test set | n | Decoder only | Gaussian loss | Difference | p | p (Holm) |
|---|---|---|---|---|---|---|
| N20EMv2 | 18 | 0.780 | 0.779 | -0.002 | 0.5862 | 1.0000 |
| CSD English | 20 | 0.762 | 0.756 | -0.006 | 0.7285 | 1.0000 |
| CSD Korean | 98 | 0.830 | 0.814 | **-0.015** | 0.0006 | 0.0036 |
| TONAS | 72 | 0.306 | 0.325 | **+0.019** | 0.0090 | 0.0361 |
| Opencpop | 206 | 0.719 | 0.713 | -0.005 | 0.9311 | 1.0000 |
| ISMIR2014 | 38 | 0.755 | 0.733 | **-0.022** | 0.0039 | 0.0193 |

## COnPOff F1 (start, pitch and end)

| Test set | n | Decoder only | Gaussian loss | Difference | p | p (Holm) |
|---|---|---|---|---|---|---|
| N20EMv2 | 18 | 0.701 | 0.705 | +0.004 | 0.3466 | 1.0000 |
| CSD English | 20 | 0.584 | 0.583 | -0.001 | 0.8695 | 1.0000 |
| CSD Korean | 98 | 0.627 | 0.633 | +0.006 | 0.0866 | 0.4094 |
| TONAS | 72 | 0.180 | 0.198 | **+0.018** | 0.0046 | 0.0274 |
| Opencpop | 206 | 0.499 | 0.514 | +0.015 | 0.0819 | 0.4094 |
| ISMIR2014 | 38 | 0.590 | 0.583 | -0.008 | 0.4414 | 1.0000 |

## Share of reference notes whose start is more than 50 ms off, per recording (lower is better)

| Test set | n | Decoder only | Gaussian loss | Difference | p | p (Holm) |
|---|---|---|---|---|---|---|
| N20EMv2 | 18 | 4.710% | 4.840% | +0.130% | 0.4802 | 1.0000 |
| CSD English | 20 | 15.860% | 16.080% | +0.220% | 0.9273 | 1.0000 |
| CSD Korean | 98 | 12.300% | 13.830% | **+1.530%** | 0.0002 | 0.0014 |
| TONAS | 72 | 8.230% | 7.350% | **-0.880%** | 0.0060 | 0.0239 |
| Opencpop | 206 | 15.680% | 16.360% | +0.680% | 0.7216 | 1.0000 |
| ISMIR2014 | 38 | 5.910% | 8.030% | **+2.120%** | 0.0035 | 0.0175 |

## Error types (share of all reference notes, decoder only → Gaussian loss)

| Test set | correct | onset_off | wrong_pitch | merged | split | missed | extra |
|---|---|---|---|---|---|---|---|
| N20EMv2 | 75.5 → 75.6% | 4.0 → 4.0% | 11.0 → 10.7% | 6.0 → 5.7% | 1.4 → 1.7% | 2.6 → 2.7% | 0.8 → 0.9% |
| CSD English | 71.4 → 71.8% | 16.6 → 16.0% | 3.4 → 3.3% | 5.7 → 5.6% | 1.2 → 1.3% | 2.3 → 2.5% | 0.2 → 0.6% |
| CSD Korean | 77.3 → 76.0% | 12.6 → 13.9% | 1.8 → 1.8% | 5.3 → 5.4% | 0.5 → 0.4% | 2.6 → 2.7% | 0.1 → 0.3% |
| TONAS | 16.5 → 18.0% | 7.8 → 6.9% | 10.2 → 10.8% | 54.2 → 52.9% | 1.7 → 2.1% | 12.3 → 12.0% | 0.1 → 0.1% |
| Opencpop | 68.3 → 67.9% | 15.2 → 15.7% | 1.4 → 1.4% | 11.7 → 11.3% | 1.3 → 1.5% | 2.2 → 2.5% | 0.3 → 0.4% |
| ISMIR2014 | 71.1 → 68.9% | 6.1 → 8.3% | 16.2 → 15.4% | 4.8 → 4.9% | 1.2 → 1.5% | 1.9 → 2.3% | 0.6 → 0.6% |

## How precise the note starts are (decoder only → Gaussian loss)

Reference notes with exactly one predicted note of the right pitch; signed error = predicted − labelled start (> 0: late).

| Test set | matched notes | median error | median abs. error | within 20 ms | within 50 ms |
|---|---|---|---|---|---|
| N20EMv2 | 4354 → 4359 | +1 → +2 ms | 8 → 11 ms | 82.8 → 75.5% | 95.6 → 95.5% |
| CSD English | 2502 → 2499 | +11 → +9 ms | 20 → 20 ms | 50.1 → 50.5% | 81.7 → 82.3% |
| CSD Korean | 13846 → 13842 | -2 → -8 ms | 21 → 23 ms | 48.7 → 46.3% | 86.2 → 84.7% |
| TONAS | 643 → 664 | +3 → +0 ms | 20 → 20 ms | 50.7 → 51.7% | 76.5 → 80.7% |
| Opencpop | 1897 → 1895 | -6 → -11 ms | 12 → 18 ms | 61.8 → 53.1% | 82.1 → 81.6% |
| ISMIR2014 | 1636 → 1634 | -14 → -16 ms | 15 → 18 ms | 63.0 → 56.0% | 93.6 → 90.8% |
