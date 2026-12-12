# Why CSD Korean gets worse after fine-tuning

Made by `tools/korean_forgetting.py`. Start error = predicted start minus labelled start, over the
reference notes that got exactly one predicted note with the right pitch (06's `correct` and `onset_off`
notes). Late / early: more than 50 ms. Legato: the note starts less than
20 ms after the previous labelled note ends (no rest in between).

## 1. The labels: same singer, different songs

| Songs | Notes | Median length | Notes < 0.25 s | Legato | Notes per second |
|---|---|---|---|---|---|
| CSD train (English 1-40) | 11577 | 0.353 s | 26.1% | 60.3% | 1.88 |
| CSD English | 2863 | 0.338 s | 31.9% | 47.3% | 1.95 |
| CSD Korean | 15432 | 0.300 s | 21.1% | 76.2% | 1.91 |

## 2. Start errors per model

| Test set | Model | Trained weights | Notes | Mean | Median | Spread (MAD) | Late | Early | Start off: all | legato | after a rest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CSD English | baseline | 0 | 2473 | +18.1 ms | +14.6 ms | 19.4 ms | 17.1% | 3.8% | 18.7% | 18.8% | 18.6% |
| CSD English | lora4 | 0.29 M | 2520 | +10.5 ms | +6.0 ms | 16.5 ms | 11.8% | 4.7% | 14.9% | 15.9% | 14.0% |
| CSD English | lora16 | 1.2 M | 2504 | +5.6 ms | +3.1 ms | 14.9 ms | 9.7% | 6.0% | 14.0% | 15.9% | 12.3% |
| CSD English | decoder | 26 M (encoder frozen) | 2502 | +16.4 ms | +11.1 ms | 17.8 ms | 15.3% | 3.0% | 16.6% | 16.1% | 17.0% |
| CSD English | full | 47 M | 2536 | +6.2 ms | +3.4 ms | 15.0 ms | 9.7% | 5.0% | 13.4% | 15.8% | 11.3% |
| CSD Korean | baseline | 0 | 13682 | +2.5 ms | +0.0 ms | 20.7 ms | 8.4% | 5.5% | 12.6% | 13.3% | 10.7% |
| CSD Korean | lora4 | 0.29 M | 13731 | -4.8 ms | -5.4 ms | 23.4 ms | 6.3% | 9.4% | 14.2% | 14.6% | 13.1% |
| CSD Korean | lora16 | 1.2 M | 13631 | -7.7 ms | -10.2 ms | 21.6 ms | 5.8% | 10.9% | 15.0% | 15.0% | 15.1% |
| CSD Korean | decoder | 26 M (encoder frozen) | 13846 | -1.7 ms | -2.1 ms | 21.9 ms | 6.8% | 7.0% | 12.6% | 13.4% | 10.2% |
| CSD Korean | full | 47 M | 13873 | -8.2 ms | -10.1 ms | 21.5 ms | 5.8% | 11.5% | 15.8% | 15.6% | 16.2% |
| N20EMv2 | baseline | 0 | 4104 | +2.5 ms | +5.7 ms | 8.3 ms | 2.3% | 4.1% | 5.6% | 8.1% | 4.9% |
| N20EMv2 | lora4 | 0.29 M | 4376 | -0.7 ms | +0.0 ms | 7.3 ms | 1.5% | 2.7% | 3.9% | 5.8% | 3.3% |
| N20EMv2 | lora16 | 1.2 M | 4389 | -0.6 ms | +0.0 ms | 6.8 ms | 1.5% | 2.5% | 3.7% | 5.0% | 3.3% |
| N20EMv2 | decoder | 26 M (encoder frozen) | 4354 | -0.1 ms | +0.5 ms | 7.8 ms | 1.6% | 2.9% | 4.0% | 5.6% | 3.6% |
| N20EMv2 | full | 47 M | 4474 | +0.1 ms | +0.0 ms | 6.8 ms | 1.5% | 1.7% | 3.0% | 4.5% | 2.6% |

## 3. Korean notes whose start goes from right to off (baseline -> fine-tune)

Became off: notes that were fully correct with the baseline and have a start more than 50 ms off after
fine-tuning. Fixed: the other way round. Legato share: of the notes that became off (all Korean notes:
see the last column). Late: of the notes that became off, the share whose new start is late.

| Model | Became off | Fixed | Net | Legato share (all notes) | Late | Median start error |
|---|---|---|---|---|---|---|
| lora4 | 937 | 685 | +252 | 75.8% (75.7%, p = 1) | 15.4% | -60 ms |
| lora16 | 1145 | 772 | +373 | 72.1% (75.7%, p = 0.0037) | 15.5% | -60 ms |
| decoder | 605 | 610 | -5 | 82.1% (75.7%, p = 0.00013) | 22.0% | -56 ms |
| full | 1271 | 825 | +446 | 72.0% (75.7%, p = 0.0013) | 16.7% | -60 ms |

## 4. Does the whole song move? (per-recording median start error, fine-tune minus baseline)

A positive change means the fine-tune puts the Korean starts later than the baseline does.
p: paired Wilcoxon over the 98 Korean recordings, not corrected.

| Model | Recordings | Median change | Recordings later | p |
|---|---|---|---|---|
| lora4 | 98 | -7.9 ms | 4% | 5.6e-15 |
| lora16 | 98 | -9.9 ms | 4% | 4.4e-16 |
| decoder | 98 | -4.7 ms | 8% | 1.1e-13 |
| full | 98 | -10.4 ms | 10% | 2.7e-15 |

## 5. Start error percentiles

| Test set | Model | 5% | 25% | 50% | 75% | 95% |
|---|---|---|---|---|---|---|
| CSD English | baseline | -44 ms | -0 ms | +15 ms | +39 ms | +79 ms |
| CSD Korean | baseline | -50 ms | -20 ms | +0 ms | +24 ms | +60 ms |
| CSD English | lora4 | -48 ms | -6 ms | +6 ms | +28 ms | +72 ms |
| CSD Korean | lora4 | -62 ms | -28 ms | -5 ms | +19 ms | +55 ms |
| CSD English | lora16 | -53 ms | -10 ms | +3 ms | +21 ms | +68 ms |
| CSD Korean | lora16 | -67 ms | -30 ms | -10 ms | +15 ms | +53 ms |
| CSD English | decoder | -39 ms | -3 ms | +11 ms | +35 ms | +75 ms |
| CSD Korean | decoder | -56 ms | -23 ms | -2 ms | +20 ms | +57 ms |
| CSD English | full | -50 ms | -10 ms | +3 ms | +22 ms | +68 ms |
| CSD Korean | full | -69 ms | -30 ms | -10 ms | +14 ms | +53 ms |

## 6. Moving every predicted note +10 ms (diagnosis only)

If the fine-tune only moved all starts earlier, moving them back would undo the loss on Korean.

| Test set | Model | Start off | Start off, moved | COnP | COnP, moved |
|---|---|---|---|---|---|
| CSD Korean | baseline | 12.6% | 14.8% | 0.8256 | 0.7985 |
| CSD Korean | decoder | 12.6% | 13.6% | 0.8297 | 0.8175 |
| CSD Korean | full | 15.8% | 15.4% | 0.7961 | 0.7944 |
| CSD English | baseline | 18.7% | 23.7% | 0.7338 | 0.6858 |
| CSD English | decoder | 16.6% | 21.5% | 0.7619 | 0.7246 |
| CSD English | full | 13.4% | 15.3% | 0.7872 | 0.7758 |
