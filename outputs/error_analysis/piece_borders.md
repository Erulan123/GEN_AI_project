# Errors at the borders of the 2.048 s pieces

Made by `tools/piece_borders.py`. Pieces are 32767 samples at 16 kHz = 2.048 s, with no overlap.
Rate in / out: the share of reference notes with that error near the border (or crossing it) and away
from it. Ratio > 1 means the error is more common at the borders. p: Fisher's exact test, two-sided,
not corrected for the many tests. Same-length ratio: the crossing ratio within groups of similar note
length (< 0.25, 0.25-0.5, 0.5-1, > 1 s), because long notes both cross more borders and get merged more.

## 1. Note starts near a border

| Run | Test set | Window | Notes near (chance) | Start off near | Start off away | Ratio | p |
|---|---|---|---|---|---|---|---|
| baseline | n20emv2_test | 50 ms | 5.2% (4.9%) | 4.9% (14/285) | 5.7% | 0.87 | 0.692 |
| baseline | n20emv2_test | 100 ms | 10.0% (9.8%) | 4.7% (26/551) | 5.7% | 0.82 | 0.380 |
| baseline | csd_test2 | 50 ms | 4.8% (4.9%) | 16.9% (23/136) | 18.8% | 0.90 | 0.653 |
| baseline | csd_test2 | 100 ms | 9.4% (9.8%) | 16.4% (44/269) | 18.9% | 0.86 | 0.325 |
| baseline | csd_test3 | 50 ms | 4.8% (4.9%) | 10.4% (78/748) | 12.8% | 0.82 | 0.063 |
| baseline | csd_test3 | 100 ms | 9.9% (9.8%) | 10.2% (156/1533) | 12.9% | 0.79 | 0.002 |
| baseline | tonas_test | 50 ms | 4.3% (4.9%) | 3.1% (4/127) | 10.2% | 0.31 | 0.006 |
| baseline | tonas_test | 100 ms | 9.2% (9.8%) | 5.8% (16/274) | 10.3% | 0.57 | 0.019 |
| baseline | opencpop_test | 50 ms | 2.8% (4.9%) | 26.6% (17/64) | 16.1% | 1.65 | 0.038 |
| baseline | opencpop_test | 100 ms | 6.8% (9.8%) | 24.4% (38/156) | 15.8% | 1.54 | 0.007 |
| baseline | ismir2014_test | 50 ms | 5.1% (4.9%) | 8.3% (9/109) | 6.8% | 1.21 | 0.558 |
| baseline | ismir2014_test | 100 ms | 10.2% (9.8%) | 5.9% (13/219) | 7.0% | 0.85 | 0.673 |
| decoder | n20emv2_test | 50 ms | 5.2% (4.9%) | 3.2% (9/285) | 4.1% | 0.77 | 0.537 |
| decoder | n20emv2_test | 100 ms | 10.0% (9.8%) | 3.6% (20/551) | 4.1% | 0.89 | 0.732 |
| decoder | csd_test2 | 50 ms | 4.8% (4.9%) | 14.0% (19/136) | 16.7% | 0.84 | 0.478 |
| decoder | csd_test2 | 100 ms | 9.4% (9.8%) | 13.4% (36/269) | 16.9% | 0.79 | 0.144 |
| decoder | csd_test3 | 50 ms | 4.8% (4.9%) | 9.6% (72/748) | 12.8% | 0.75 | 0.011 |
| decoder | csd_test3 | 100 ms | 9.9% (9.8%) | 10.2% (157/1533) | 12.9% | 0.80 | 0.003 |
| decoder | tonas_test | 50 ms | 4.3% (4.9%) | 4.7% (6/127) | 7.9% | 0.60 | 0.235 |
| decoder | tonas_test | 100 ms | 9.2% (9.8%) | 4.7% (13/274) | 8.1% | 0.59 | 0.057 |
| decoder | opencpop_test | 50 ms | 2.8% (4.9%) | 18.8% (12/64) | 15.1% | 1.24 | 0.381 |
| decoder | opencpop_test | 100 ms | 6.8% (9.8%) | 18.6% (29/156) | 14.9% | 1.24 | 0.247 |
| decoder | ismir2014_test | 50 ms | 5.1% (4.9%) | 6.4% (7/109) | 6.1% | 1.05 | 0.837 |
| decoder | ismir2014_test | 100 ms | 10.2% (9.8%) | 6.4% (14/219) | 6.1% | 1.05 | 0.882 |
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

## 2. Notes that cross a border

| Run | Test set | Error | Notes crossing | Rate crossing | Rate inside one piece | Ratio | Same-length ratio | p | Extra errors (share of all of that type) |
|---|---|---|---|---|---|---|---|---|---|
| baseline | n20emv2_test | split | 21.3% | 6.0% (70) | 3.8% | 1.58 | 0.98 | 0.001 | 26 (11.0%) |
| baseline | n20emv2_test | merged | 21.3% | 6.2% (73) | 6.3% | 0.98 | 1.07 | 0.946 | -1 (-0.4%) |
| baseline | n20emv2_test | missed | 21.3% | 6.0% (70) | 1.5% | 3.86 | 3.87 | < 0.001 | 52 (37.9%) |
| baseline | csd_test2 | split | 17.6% | 3.8% (19) | 2.2% | 1.71 | 1.58 | 0.056 | 8 (11.1%) |
| baseline | csd_test2 | merged | 17.6% | 4.8% (24) | 6.6% | 0.72 | 1.14 | 0.130 | -9 (-5.2%) |
| baseline | csd_test2 | missed | 17.6% | 4.4% (22) | 1.4% | 3.03 | 3.63 | < 0.001 | 15 (26.3%) |
| baseline | csd_test3 | split | 21.0% | 0.8% (25) | 0.5% | 1.49 | 1.28 | 0.089 | 8 (9.4%) |
| baseline | csd_test3 | merged | 21.0% | 5.5% (178) | 6.8% | 0.81 | 1.07 | 0.008 | -41 (-4.1%) |
| baseline | csd_test3 | missed | 21.0% | 3.6% (115) | 1.9% | 1.89 | 2.13 | < 0.001 | 54 (15.8%) |
| baseline | tonas_test | split | 14.9% | 5.0% (22) | 4.1% | 1.22 | 0.75 | 0.369 | 4 (3.2%) |
| baseline | tonas_test | merged | 14.9% | 42.0% (186) | 46.2% | 0.91 | 1.00 | 0.109 | -19 (-1.4%) |
| baseline | tonas_test | missed | 14.9% | 20.5% (91) | 12.6% | 1.63 | 1.65 | < 0.001 | 35 (8.5%) |
| baseline | opencpop_test | split | 11.1% | 2.8% (7) | 3.8% | 0.73 | 0.57 | 0.592 | -3 (-3.1%) |
| baseline | opencpop_test | merged | 11.1% | 13.4% (34) | 9.7% | 1.38 | 1.08 | 0.077 | 9 (4.0%) |
| baseline | opencpop_test | missed | 11.1% | 3.9% (10) | 2.0% | 1.99 | 1.94 | 0.064 | 5 (10.0%) |
| baseline | ismir2014_test | split | 16.9% | 5.5% (20) | 3.9% | 1.42 | 1.08 | 0.151 | 6 (6.7%) |
| baseline | ismir2014_test | merged | 16.9% | 4.7% (17) | 5.9% | 0.79 | 0.91 | 0.388 | -5 (-3.8%) |
| baseline | ismir2014_test | missed | 16.9% | 3.3% (12) | 1.6% | 2.10 | 1.98 | 0.033 | 6 (15.7%) |
| decoder | n20emv2_test | split | 21.3% | 1.9% (22) | 1.2% | 1.51 | 0.73 | 0.119 | 7 (9.7%) |
| decoder | n20emv2_test | merged | 21.3% | 5.4% (63) | 6.1% | 0.88 | 1.03 | 0.367 | -9 (-2.7%) |
| decoder | n20emv2_test | missed | 21.3% | 4.9% (57) | 2.0% | 2.45 | 2.51 | < 0.001 | 34 (23.6%) |
| decoder | csd_test2 | split | 17.6% | 1.4% (7) | 1.1% | 1.21 | 1.13 | 0.650 | 1 (3.6%) |
| decoder | csd_test2 | merged | 17.6% | 5.6% (28) | 5.8% | 0.96 | 1.56 | 0.916 | -1 (-0.6%) |
| decoder | csd_test2 | missed | 17.6% | 4.4% (22) | 1.9% | 2.34 | 3.50 | 0.002 | 13 (19.1%) |
| decoder | csd_test3 | split | 21.0% | 0.9% (28) | 0.4% | 1.95 | 2.20 | 0.006 | 14 (16.7%) |
| decoder | csd_test3 | merged | 21.0% | 4.9% (159) | 5.4% | 0.91 | 1.20 | 0.270 | -17 (-2.0%) |
| decoder | csd_test3 | missed | 21.0% | 3.1% (99) | 2.5% | 1.24 | 1.59 | 0.062 | 19 (4.8%) |
| decoder | tonas_test | split | 14.9% | 3.8% (17) | 1.3% | 2.87 | 1.14 | < 0.001 | 11 (21.7%) |
| decoder | tonas_test | merged | 14.9% | 44.5% (197) | 55.9% | 0.80 | 0.91 | < 0.001 | -51 (-3.1%) |
| decoder | tonas_test | missed | 14.9% | 19.0% (84) | 11.1% | 1.71 | 1.89 | < 0.001 | 35 (9.5%) |
| decoder | opencpop_test | split | 11.1% | 1.6% (4) | 1.3% | 1.23 | 1.03 | 0.570 | 1 (2.5%) |
| decoder | opencpop_test | merged | 11.1% | 15.4% (39) | 11.3% | 1.36 | 1.10 | 0.062 | 10 (3.9%) |
| decoder | opencpop_test | missed | 11.1% | 5.5% (14) | 1.8% | 3.02 | 3.31 | < 0.001 | 9 (18.4%) |
| decoder | ismir2014_test | split | 16.9% | 1.4% (5) | 1.1% | 1.23 | 1.26 | 0.599 | 1 (3.7%) |
| decoder | ismir2014_test | merged | 16.9% | 3.3% (12) | 5.1% | 0.65 | 0.71 | 0.177 | -7 (-6.4%) |
| decoder | ismir2014_test | missed | 16.9% | 3.6% (13) | 1.5% | 2.36 | 2.33 | 0.017 | 7 (18.7%) |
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

## 3. Predicted starts in the first 10 ms of a piece

| Run | Test set | Share of predicted starts | Chance |
|---|---|---|---|
| baseline | n20emv2_test | 0.1% (5) | 0.5% |
| baseline | csd_test2 | 0.2% (5) | 0.5% |
| baseline | csd_test3 | 0.1% (8) | 0.5% |
| baseline | tonas_test | 0.2% (3) | 0.5% |
| baseline | opencpop_test | 0.0% (0) | 0.5% |
| baseline | ismir2014_test | 0.0% (1) | 0.5% |
| decoder | n20emv2_test | 0.1% (6) | 0.5% |
| decoder | csd_test2 | 0.0% (0) | 0.5% |
| decoder | csd_test3 | 0.2% (23) | 0.5% |
| decoder | tonas_test | 0.1% (1) | 0.5% |
| decoder | opencpop_test | 0.1% (1) | 0.5% |
| decoder | ismir2014_test | 0.2% (3) | 0.5% |
| full | n20emv2_test | 0.1% (5) | 0.5% |
| full | csd_test2 | 0.1% (2) | 0.5% |
| full | csd_test3 | 0.1% (13) | 0.5% |
| full | tonas_test | 0.2% (3) | 0.5% |
| full | opencpop_test | 0.0% (0) | 0.5% |
| full | ismir2014_test | 0.1% (2) | 0.5% |

## 4. Missed notes that cross a border, by how long before the border they start

All test sets together. A note that starts just before a border is barely in the first piece, and starts before the second one.

| Run | Starts before the border | Notes | Missed | Missed, notes inside one piece |
|---|---|---|---|---|
| baseline | 0-50 ms | 752 | 24.3% (183) | 2.8% |
| baseline | 50-100 ms | 765 | 9.3% (71) | 2.8% |
| baseline | 100-250 ms | 1928 | 1.9% (36) | 2.8% |
| baseline | 250-500 ms | 1463 | 0.5% (7) | 2.8% |
| baseline | 500-1000 ms | 793 | 1.0% (8) | 2.8% |
| baseline | > 1000 ms | 276 | 5.4% (15) | 2.8% |
| decoder | 0-50 ms | 752 | 23.7% (178) | 3.1% |
| decoder | 50-100 ms | 765 | 7.2% (55) | 3.1% |
| decoder | 100-250 ms | 1928 | 1.8% (35) | 3.1% |
| decoder | 250-500 ms | 1463 | 0.3% (4) | 3.1% |
| decoder | 500-1000 ms | 793 | 0.9% (7) | 3.1% |
| decoder | > 1000 ms | 276 | 3.6% (10) | 3.1% |
| full | 0-50 ms | 752 | 26.6% (200) | 2.9% |
| full | 50-100 ms | 765 | 9.8% (75) | 2.9% |
| full | 100-250 ms | 1928 | 1.5% (28) | 2.9% |
| full | 250-500 ms | 1463 | 0.4% (6) | 2.9% |
| full | 500-1000 ms | 793 | 0.5% (4) | 2.9% |
| full | > 1000 ms | 276 | 3.6% (10) | 2.9% |
