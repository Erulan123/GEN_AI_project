# Overlapping pieces: normal run, run shifted by half a piece, and the two joined

Made by `tools/overlap_summary.py`. `full_shift`: `05_transcribe.py --shift 1.024`, so its piece borders
fall in the middle of the normal pieces. `full_overlap`: `scripts/13_overlap.py`, each note from the normal
run if it starts at least 0.512 s from a normal border, else from the shifted run. The borders below are
always the normal run's borders (k x 2.048 s), the ones where the misses were found.

## COnP F1 by test set

| Test set | full | full_shift | full_overlap |
|---|---|---|---|
| n20emv2_test | 0.809 | 0.807 | 0.836 |
| csd_test2 | 0.787 | 0.801 | 0.807 |
| csd_test3 | 0.796 | 0.789 | 0.803 |
| tonas_test | 0.325 | 0.315 | 0.334 |
| opencpop_test | 0.699 | 0.670 | 0.702 |
| ismir2014_test | 0.780 | 0.789 | 0.810 |
| mean of the sets | 0.699 | 0.695 | 0.715 |

## Missed notes

Near a border: reference notes that cross a normal border and start less than 50 ms before it.

| Run | Missed, all notes | Missed near a border | Missed inside one piece |
|---|---|---|---|
| full | 1050 of 31220 (3.4%) | 200 of 752 (26.6%) | 3.3% (mean of the sets) |
| full_shift | 1065 of 31220 (3.4%) | 10 of 752 (1.3%) | 4.4% (mean of the sets) |
| full_overlap | 656 of 31220 (2.1%) | 12 of 752 (1.6%) | 2.8% (mean of the sets) |

## Missed, notes crossing a normal border, by how long before the border they start

| Starts before the border | full | full_shift | full_overlap |
|---|---|---|---|
| 0-50 ms | 26.6% (200/752) | 1.3% (10/752) | 1.6% (12/752) |
| 50-100 ms | 9.8% (75/765) | 0.8% (6/765) | 2.0% (15/765) |
| 100-250 ms | 1.5% (28/1928) | 0.7% (13/1928) | 0.8% (15/1928) |
| 250-500 ms | 0.4% (6/1463) | 0.6% (9/1463) | 1.2% (18/1463) |
| 500-1000 ms | 0.5% (4/793) | 2.3% (18/793) | 1.9% (15/793) |
| > 1000 ms | 3.6% (10/276) | 12.0% (33/276) | 2.2% (6/276) |
