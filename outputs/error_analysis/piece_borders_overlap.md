# Errors at the borders of the 2.048 s pieces

Made by `tools/piece_borders.py`. Pieces are 32767 samples at 16 kHz = 2.048 s, with no overlap.
Rate in / out: the share of reference notes with that error near the border (or crossing it) and away
from it. Ratio > 1 means the error is more common at the borders. p: Fisher's exact test, two-sided,
not corrected for the many tests. Same-length ratio: the crossing ratio within groups of similar note
length (< 0.25, 0.25-0.5, 0.5-1, > 1 s), because long notes both cross more borders and get merged more.

## 1. Note starts near a border

| Run | Test set | Window | Notes near (chance) | Start off near | Start off away | Ratio | p |
|---|---|---|---|---|---|---|---|
| full | n20emv2_test | 50 ms | 5.2% (4.9%) | 2.5% (7/285) | 3.0% | 0.81 | 0.722 |
| full | n20emv2_test | 100 ms | 10.0% (9.8%) | 2.0% (11/551) | 3.1% | 0.64 | 0.186 |
| full | csd_test2 | 50 ms | 4.8% (4.9%) | 7.4% (10/136) | 13.7% | 0.54 | 0.038 |
| full | csd_test2 | 100 ms | 9.4% (9.8%) | 12.6% (34/269) | 13.5% | 0.94 | 0.778 |
| full | csd_test3 | 50 ms | 4.8% (4.9%) | 12.2% (91/748) | 15.9% | 0.76 | 0.005 |
| full | csd_test3 | 100 ms | 9.9% (9.8%) | 12.6% (193/1533) | 16.1% | 0.78 | < 0.001 |
| full | tonas_test | 50 ms | 4.3% (4.9%) | 2.4% (3/127) | 5.7% | 0.41 | 0.116 |
| full | tonas_test | 100 ms | 9.2% (9.8%) | 1.8% (5/274) | 6.0% | 0.31 | 0.002 |
| full | opencpop_test | 50 ms | 2.8% (4.9%) | 23.4% (15/64) | 16.7% | 1.40 | 0.175 |
| full | opencpop_test | 100 ms | 6.8% (9.8%) | 23.1% (36/156) | 16.5% | 1.40 | 0.046 |
| full | ismir2014_test | 50 ms | 5.1% (4.9%) | 7.3% (8/109) | 6.7% | 1.10 | 0.696 |
| full | ismir2014_test | 100 ms | 10.2% (9.8%) | 6.4% (14/219) | 6.7% | 0.95 | 1.000 |
| full_shift | n20emv2_test | 50 ms | 5.2% (4.9%) | 3.9% (11/285) | 3.2% | 1.19 | 0.496 |
| full_shift | n20emv2_test | 100 ms | 10.0% (9.8%) | 3.1% (17/551) | 3.3% | 0.94 | 0.900 |
| full_shift | csd_test2 | 50 ms | 4.8% (4.9%) | 11.8% (16/136) | 13.0% | 0.91 | 0.793 |
| full_shift | csd_test2 | 100 ms | 9.4% (9.8%) | 16.7% (45/269) | 12.5% | 1.34 | 0.056 |
| full_shift | csd_test3 | 50 ms | 4.8% (4.9%) | 14.7% (110/748) | 15.5% | 0.95 | 0.604 |
| full_shift | csd_test3 | 100 ms | 9.9% (9.8%) | 15.6% (239/1533) | 15.4% | 1.01 | 0.852 |
| full_shift | tonas_test | 50 ms | 4.3% (4.9%) | 6.3% (8/127) | 5.8% | 1.09 | 0.701 |
| full_shift | tonas_test | 100 ms | 9.2% (9.8%) | 5.8% (16/274) | 5.8% | 1.01 | 1.000 |
| full_shift | opencpop_test | 50 ms | 2.8% (4.9%) | 21.9% (14/64) | 18.5% | 1.18 | 0.514 |
| full_shift | opencpop_test | 100 ms | 6.8% (9.8%) | 23.1% (36/156) | 18.3% | 1.26 | 0.137 |
| full_shift | ismir2014_test | 50 ms | 5.1% (4.9%) | 5.5% (6/109) | 5.5% | 1.00 | 1.000 |
| full_shift | ismir2014_test | 100 ms | 10.2% (9.8%) | 3.7% (8/219) | 5.7% | 0.64 | 0.273 |
| full_overlap | n20emv2_test | 50 ms | 5.2% (4.9%) | 3.9% (11/285) | 3.3% | 1.17 | 0.608 |
| full_overlap | n20emv2_test | 100 ms | 10.0% (9.8%) | 3.1% (17/551) | 3.3% | 0.92 | 0.900 |
| full_overlap | csd_test2 | 50 ms | 4.8% (4.9%) | 11.8% (16/136) | 13.4% | 0.88 | 0.698 |
| full_overlap | csd_test2 | 100 ms | 9.4% (9.8%) | 16.7% (45/269) | 13.0% | 1.29 | 0.090 |
| full_overlap | csd_test3 | 50 ms | 4.8% (4.9%) | 14.7% (110/748) | 16.4% | 0.90 | 0.243 |
| full_overlap | csd_test3 | 100 ms | 9.9% (9.8%) | 15.6% (239/1533) | 16.4% | 0.95 | 0.423 |
| full_overlap | tonas_test | 50 ms | 4.3% (4.9%) | 6.3% (8/127) | 5.7% | 1.10 | 0.699 |
| full_overlap | tonas_test | 100 ms | 9.2% (9.8%) | 5.8% (16/274) | 5.8% | 1.01 | 0.892 |
| full_overlap | opencpop_test | 50 ms | 2.8% (4.9%) | 21.9% (14/64) | 17.3% | 1.26 | 0.320 |
| full_overlap | opencpop_test | 100 ms | 6.8% (9.8%) | 23.1% (36/156) | 17.1% | 1.35 | 0.063 |
| full_overlap | ismir2014_test | 50 ms | 5.1% (4.9%) | 6.4% (7/109) | 6.3% | 1.02 | 0.842 |
| full_overlap | ismir2014_test | 100 ms | 10.2% (9.8%) | 4.1% (9/219) | 6.6% | 0.63 | 0.187 |

## 2. Notes that cross a border

| Run | Test set | Error | Notes crossing | Rate crossing | Rate inside one piece | Ratio | Same-length ratio | p | Extra errors (share of all of that type) |
|---|---|---|---|---|---|---|---|---|---|
| full | n20emv2_test | split | 21.3% | 2.0% (24) | 0.9% | 2.40 | 1.64 | 0.001 | 14 (22.9%) |
| full | n20emv2_test | merged | 21.3% | 5.0% (59) | 4.8% | 1.04 | 1.13 | 0.760 | 2 (0.9%) |
| full | n20emv2_test | missed | 21.3% | 4.0% (47) | 1.9% | 2.14 | 2.64 | < 0.001 | 25 (19.6%) |
| full | csd_test2 | split | 17.6% | 1.0% (5) | 0.9% | 1.06 | 0.92 | 0.803 | 0 (1.1%) |
| full | csd_test2 | merged | 17.6% | 5.2% (26) | 5.9% | 0.87 | 1.45 | 0.599 | -4 (-2.4%) |
| full | csd_test2 | missed | 17.6% | 5.6% (28) | 1.2% | 4.52 | 4.13 | < 0.001 | 22 (38.3%) |
| full | csd_test3 | split | 21.0% | 0.8% (26) | 0.5% | 1.69 | 2.00 | 0.031 | 11 (12.6%) |
| full | csd_test3 | merged | 21.0% | 4.4% (144) | 5.6% | 0.79 | 1.05 | 0.010 | -37 (-4.5%) |
| full | csd_test3 | missed | 21.0% | 4.2% (135) | 2.3% | 1.82 | 2.12 | < 0.001 | 61 (14.6%) |
| full | tonas_test | split | 14.9% | 2.7% (12) | 1.0% | 2.65 | 1.20 | 0.009 | 7 (19.6%) |
| full | tonas_test | merged | 14.9% | 47.6% (211) | 55.2% | 0.86 | 0.97 | 0.003 | -34 (-2.1%) |
| full | tonas_test | missed | 14.9% | 19.4% (86) | 10.7% | 1.81 | 1.85 | < 0.001 | 38 (10.7%) |
| full | opencpop_test | split | 11.1% | 1.6% (4) | 1.2% | 1.33 | 1.10 | 0.544 | 1 (3.5%) |
| full | opencpop_test | merged | 11.1% | 13.8% (35) | 12.1% | 1.14 | 0.88 | 0.419 | 4 (1.5%) |
| full | opencpop_test | missed | 11.1% | 5.1% (13) | 1.3% | 3.84 | 4.14 | < 0.001 | 10 (24.0%) |
| full | ismir2014_test | split | 16.9% | 1.6% (6) | 1.1% | 1.55 | 1.48 | 0.417 | 2 (8.5%) |
| full | ismir2014_test | merged | 16.9% | 2.7% (10) | 4.1% | 0.67 | 0.77 | 0.295 | -5 (-5.9%) |
| full | ismir2014_test | missed | 16.9% | 3.8% (14) | 2.1% | 1.85 | 1.93 | 0.057 | 6 (12.6%) |
| full_shift | n20emv2_test | split | 21.3% | 2.2% (26) | 1.0% | 2.29 | 1.41 | 0.001 | 15 (21.5%) |
| full_shift | n20emv2_test | merged | 21.3% | 5.3% (62) | 4.7% | 1.12 | 1.14 | 0.443 | 7 (2.5%) |
| full_shift | n20emv2_test | missed | 21.3% | 0.9% (10) | 2.7% | 0.31 | 0.31 | < 0.001 | -22 (-17.2%) |
| full_shift | csd_test2 | split | 17.6% | 0.8% (4) | 1.0% | 0.78 | 0.70 | 0.806 | -1 (-4.0%) |
| full_shift | csd_test2 | merged | 17.6% | 2.4% (12) | 6.8% | 0.35 | 0.52 | < 0.001 | -22 (-12.9%) |
| full_shift | csd_test2 | missed | 17.6% | 0.8% (4) | 2.5% | 0.32 | 0.23 | 0.018 | -9 (-13.7%) |
| full_shift | csd_test3 | split | 21.0% | 0.5% (17) | 0.5% | 0.96 | 1.06 | 1.000 | -1 (-0.9%) |
| full_shift | csd_test3 | merged | 21.0% | 3.3% (107) | 6.3% | 0.53 | 0.67 | < 0.001 | -96 (-11.0%) |
| full_shift | csd_test3 | missed | 21.0% | 0.9% (28) | 3.0% | 0.29 | 0.27 | < 0.001 | -68 (-17.4%) |
| full_shift | tonas_test | split | 14.9% | 3.4% (15) | 0.9% | 3.91 | 1.59 | < 0.001 | 11 (30.2%) |
| full_shift | tonas_test | merged | 14.9% | 51.5% (228) | 53.2% | 0.97 | 1.12 | 0.503 | -8 (-0.5%) |
| full_shift | tonas_test | missed | 14.9% | 8.8% (39) | 13.6% | 0.65 | 0.52 | 0.006 | -21 (-5.5%) |
| full_shift | opencpop_test | split | 11.1% | 1.6% (4) | 0.8% | 1.88 | 1.63 | 0.282 | 2 (8.9%) |
| full_shift | opencpop_test | merged | 11.1% | 13.4% (34) | 12.2% | 1.10 | 0.89 | 0.612 | 3 (1.1%) |
| full_shift | opencpop_test | missed | 11.1% | 2.0% (5) | 2.8% | 0.71 | 0.38 | 0.678 | -2 (-3.3%) |
| full_shift | ismir2014_test | split | 16.9% | 1.4% (5) | 1.0% | 1.36 | 1.23 | 0.574 | 1 (5.8%) |
| full_shift | ismir2014_test | merged | 16.9% | 4.4% (16) | 5.8% | 0.75 | 0.85 | 0.318 | -5 (-4.3%) |
| full_shift | ismir2014_test | missed | 16.9% | 0.8% (3) | 2.1% | 0.40 | 0.27 | 0.136 | -5 (-11.4%) |
| full_overlap | n20emv2_test | split | 21.3% | 2.1% (25) | 0.9% | 2.50 | 1.57 | < 0.001 | 15 (24.2%) |
| full_overlap | n20emv2_test | merged | 21.3% | 6.1% (72) | 5.1% | 1.19 | 1.18 | 0.188 | 12 (4.0%) |
| full_overlap | n20emv2_test | missed | 21.3% | 0.3% (3) | 1.2% | 0.22 | 0.42 | 0.004 | -11 (-19.9%) |
| full_overlap | csd_test2 | split | 17.6% | 1.0% (5) | 0.8% | 1.30 | 1.45 | 0.583 | 1 (5.0%) |
| full_overlap | csd_test2 | merged | 17.6% | 3.0% (15) | 6.3% | 0.47 | 0.66 | 0.003 | -17 (-10.3%) |
| full_overlap | csd_test2 | missed | 17.6% | 0.8% (4) | 1.1% | 0.69 | 0.90 | 0.638 | -2 (-5.7%) |
| full_overlap | csd_test3 | split | 21.0% | 0.4% (13) | 0.5% | 0.86 | 1.07 | 0.768 | -2 (-3.1%) |
| full_overlap | csd_test3 | merged | 21.0% | 3.6% (118) | 5.4% | 0.67 | 0.83 | < 0.001 | -58 (-7.4%) |
| full_overlap | csd_test3 | missed | 21.0% | 1.0% (32) | 1.5% | 0.65 | 0.85 | 0.023 | -17 (-7.9%) |
| full_overlap | tonas_test | split | 14.9% | 3.6% (16) | 0.9% | 4.17 | 1.67 | < 0.001 | 12 (32.0%) |
| full_overlap | tonas_test | merged | 14.9% | 52.8% (234) | 55.9% | 0.94 | 1.07 | 0.234 | -14 (-0.8%) |
| full_overlap | tonas_test | missed | 14.9% | 8.1% (36) | 10.8% | 0.75 | 0.79 | 0.092 | -12 (-3.8%) |
| full_overlap | opencpop_test | split | 11.1% | 1.6% (4) | 1.0% | 1.52 | 1.25 | 0.515 | 1 (5.5%) |
| full_overlap | opencpop_test | merged | 11.1% | 15.4% (39) | 11.7% | 1.31 | 1.01 | 0.102 | 9 (3.4%) |
| full_overlap | opencpop_test | missed | 11.1% | 0.0% (0) | 1.3% | 0.00 | 0.00 | 0.107 | -3 (-12.5%) |
| full_overlap | ismir2014_test | split | 16.9% | 1.4% (5) | 1.0% | 1.36 | 1.33 | 0.574 | 1 (5.8%) |
| full_overlap | ismir2014_test | merged | 16.9% | 4.4% (16) | 5.3% | 0.83 | 0.94 | 0.601 | -3 (-2.9%) |
| full_overlap | ismir2014_test | missed | 16.9% | 1.6% (6) | 0.7% | 2.26 | 1.99 | 0.116 | 3 (17.6%) |

## 3. Predicted starts in the first 10 ms of a piece

| Run | Test set | Share of predicted starts | Chance |
|---|---|---|---|
| full | n20emv2_test | 0.1% (5) | 0.5% |
| full | csd_test2 | 0.1% (2) | 0.5% |
| full | csd_test3 | 0.1% (13) | 0.5% |
| full | tonas_test | 0.2% (3) | 0.5% |
| full | opencpop_test | 0.0% (0) | 0.5% |
| full | ismir2014_test | 0.1% (2) | 0.5% |
| full_shift | n20emv2_test | 0.4% (24) | 0.5% |
| full_shift | csd_test2 | 0.4% (12) | 0.5% |
| full_shift | csd_test3 | 0.5% (79) | 0.5% |
| full_shift | tonas_test | 0.6% (8) | 0.5% |
| full_shift | opencpop_test | 0.4% (3) | 0.5% |
| full_shift | ismir2014_test | 0.4% (8) | 0.5% |
| full_overlap | n20emv2_test | 0.5% (26) | 0.5% |
| full_overlap | csd_test2 | 0.4% (12) | 0.5% |
| full_overlap | csd_test3 | 0.5% (79) | 0.5% |
| full_overlap | tonas_test | 0.7% (9) | 0.5% |
| full_overlap | opencpop_test | 0.4% (3) | 0.5% |
| full_overlap | ismir2014_test | 0.4% (8) | 0.5% |

## 4. Missed notes that cross a border, by how long before the border they start

All test sets together. A note that starts just before a border is barely in the first piece, and starts before the second one.

| Run | Starts before the border | Notes | Missed | Missed, notes inside one piece |
|---|---|---|---|---|
| full | 0-50 ms | 752 | 26.6% (200) | 2.9% |
| full | 50-100 ms | 765 | 9.8% (75) | 2.9% |
| full | 100-250 ms | 1928 | 1.5% (28) | 2.9% |
| full | 250-500 ms | 1463 | 0.4% (6) | 2.9% |
| full | 500-1000 ms | 793 | 0.5% (4) | 2.9% |
| full | > 1000 ms | 276 | 3.6% (10) | 2.9% |
| full_shift | 0-50 ms | 752 | 1.3% (10) | 3.9% |
| full_shift | 50-100 ms | 765 | 0.8% (6) | 3.9% |
| full_shift | 100-250 ms | 1928 | 0.7% (13) | 3.9% |
| full_shift | 250-500 ms | 1463 | 0.6% (9) | 3.9% |
| full_shift | 500-1000 ms | 793 | 2.3% (18) | 3.9% |
| full_shift | > 1000 ms | 276 | 12.0% (33) | 3.9% |
| full_overlap | 0-50 ms | 752 | 1.6% (12) | 2.3% |
| full_overlap | 50-100 ms | 765 | 2.0% (15) | 2.3% |
| full_overlap | 100-250 ms | 1928 | 0.8% (15) | 2.3% |
| full_overlap | 250-500 ms | 1463 | 1.2% (18) | 2.3% |
| full_overlap | 500-1000 ms | 793 | 1.9% (15) | 2.3% |
| full_overlap | > 1000 ms | 276 | 2.2% (6) | 2.3% |
