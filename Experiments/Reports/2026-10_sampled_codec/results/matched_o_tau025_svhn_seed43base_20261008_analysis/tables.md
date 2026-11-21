### Matched median stage RD measurements

Cumulative bits/float; medians over fit seeds 43–45. F* is one fixed seed-43 starting model.
Fine-tuned priors are directly measured at every stage; marginal is measured only as a final total.
F*'s joint-prior column is frozen CE, and its refitted-prior columns are unavailable.

| Method | Stage | Marginal | Joint/pre-fit prior | Temporal prior | Refitted full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.363550 | — | 0.357779 | 0.363216 | — | 0.363216 | -3.601309 (66.059390%) |
| O | 2 | — | 0.452905 | — | 0.437813 | 0.443594 | — | 0.443594 | -5.070811 (55.777553%) |
| O | 3 | 1.170209 | 0.733659 | — | 0.599014 | 0.604181 | — | 0.604181 | -7.032092 (44.503628%) |
| O_tau025 | 1 | — | 0.366170 | — | 0.353358 | 0.358548 | — | 0.358548 | -3.786906 (64.662827%) |
| O_tau025 | 2 | — | 0.509794 | — | 0.426559 | 0.431863 | — | 0.431863 | -4.513285 (59.475175%) |
| O_tau025 | 3 | 1.165070 | 0.643560 | — | 0.598527 | 0.604500 | — | 0.604500 | -7.153676 (43.885010%) |
| F* | 1 | — | 0.366520 | — | — | 0.372292 | — | 0.372292 | -3.093789 (70.034263%) |
| F* | 2 | — | 0.490296 | — | — | 0.496130 | — | 0.496130 | -4.631368 (58.672093%) |
| F* | 3 | 1.784724 | 0.765840 | — | — | 0.771315 | — | 0.771315 | -8.779112 (36.395226%) |
| S_tau025 | 1 | — | 0.283551 | — | 0.277417 | 0.282259 | — | 0.282259 | -3.203784 (69.152961%) |
| S_tau025 | 2 | — | 0.425918 | — | 0.399176 | 0.404137 | — | 0.404137 | -4.458321 (59.852731%) |
| S_tau025 | 3 | 1.498782 | 0.715245 | — | 0.614682 | 0.620495 | — | 0.620495 | -7.603128 (41.671929%) |
| T | 1 | — | 0.345456 | 0.342410 | 0.335445 | 0.347759 | 0.347759 | 0.340718 | -3.015186 (70.670910%) |
| T | 2 | — | 0.453614 | 0.438287 | 0.413998 | 0.443515 | 0.443515 | 0.419533 | -4.274996 (61.129411%) |
| T | 3 | 1.505803 | 0.764601 | 0.745363 | 0.713126 | 0.751724 | 0.751724 | 0.719646 | -8.443663 (37.828303%) |

### Equal-distortion rate changes (%)

Row versus column; negative favors the row. Both directions are recomputed.
Coverage: one client/round, all three fit seeds for O/O_tau025/S_tau025/T; F* fixed. No clients excluded.
With/without symmetric whole-window client exclusions is identical (1/1 target retained).

Full-SI rANS, all measured clients (client 0):

```text
                     O   O_tau025         F*   S_tau025          T
          O     +0.000     -1.916    -12.444     +2.635     -4.619
   O_tau025     +1.953     +0.000    -10.656     +4.194     -2.820
         F*    +14.212    +11.926     +0.000    +17.233     +7.600
   S_tau025     -2.567     -4.025    -14.700     +0.000     -7.552
          T     +4.843     +2.902     -7.063     +8.169     +0.000
```

Full-SI rANS, with symmetric client exclusions (none):

```text
                     O   O_tau025         F*   S_tau025          T
          O     +0.000     -1.916    -12.444     +2.635     -4.619
   O_tau025     +1.953     +0.000    -10.656     +4.194     -2.820
         F*    +14.212    +11.926     +0.000    +17.233     +7.600
   S_tau025     -2.567     -4.025    -14.700     +0.000     -7.552
          T     +4.843     +2.902     -7.063     +8.169     +0.000
```

Native transport (T uses temporal SI), all clients and no-exclusion retained population:

```text
                     O   O_tau025         F*   S_tau025          T
          O     +0.000     -1.916    -12.444     +2.635     -9.246
   O_tau025     +1.953     +0.000    -10.656     +4.194     -7.553
         F*    +14.212    +11.926     +0.000    +17.233     +2.667
   S_tau025     -2.567     -4.025    -14.700     +0.000    -11.883
          T    +10.188     +8.170     -2.598    +13.486     +0.000
```

### Individual fit-seed raw metrics

| Method | Seed | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Full-SI rANS | WMAPE % | Quantizer fit s | Prior-fit/encode s | Decode s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O | 43 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | 0.706208 | 37.495509 | 129.885737 | 86.494417 | 18.770758 |
| O | 44 | 1.170209 | 0.743691 | — | 0.599014 | 0.604181 | 0.604181 | 44.503628 | 132.678187 | 81.312300 | 17.459393 |
| O | 45 | 1.048250 | 0.588008 | — | 0.565294 | 0.571412 | 0.571412 | 47.404830 | 115.487408 | 64.316204 | 15.891779 |
| O_tau025 | 43 | 1.709384 | 0.694298 | — | 0.662048 | 0.667742 | 0.667742 | 40.205969 | 167.780231 | 63.765543 | 16.048104 |
| O_tau025 | 44 | 1.165070 | 0.629252 | — | 0.598527 | 0.604500 | 0.604500 | 43.885010 | 221.618731 | 64.206242 | 16.183633 |
| O_tau025 | 45 | 0.876503 | 0.643560 | — | 0.484138 | 0.489693 | 0.489693 | 52.483861 | 113.116712 | 63.920530 | 15.887553 |
| S_tau025 | 43 | 1.498782 | 0.832966 | — | 0.614682 | 0.620495 | 0.620495 | 41.671929 | 168.489269 | 82.214165 | 18.690400 |
| S_tau025 | 44 | 1.580731 | 0.715245 | — | 0.679272 | 0.684919 | 0.684919 | 37.096467 | 102.918102 | 64.415337 | 16.104390 |
| S_tau025 | 45 | 1.256194 | 0.569899 | — | 0.526909 | 0.532379 | 0.532379 | 49.298637 | 152.869870 | 64.412850 | 15.928421 |
| T | 43 | 1.778716 | 0.764601 | 0.745363 | 0.713126 | 0.751724 | 0.719646 | 37.828303 | 108.811647 | 128.194044 | 10.593880 |
| T | 44 | 1.171906 | 0.651254 | 0.637731 | 0.612115 | 0.643614 | 0.617768 | 46.852198 | 107.229120 | 125.467291 | 10.779940 |
| T | 45 | 1.505803 | 0.779626 | 0.752168 | 0.719362 | 0.758278 | 0.726067 | 36.661303 | 108.354681 | 124.876563 | 11.219671 |

### Paired-seed comparisons

Directed full-SI rANS gaps versus the same-seed reference; seed-gap medians are separate from median-curve gaps.

| Method | Reference | Seed 43 | Seed 44 | Seed 45 | Valid pairs | Median paired gap % | Directed median-curve gap % |
|---|---|---:|---:|---:|---:|---:|---:|
| O_tau025 | O | +7.670517 | -4.659207 | -1.564142 | 3/3 | -1.564142 | +1.953427 |
| S_tau025 | O | +4.570148 | -9.963724 | -3.497871 | 3/3 | -3.497871 | -2.567006 |
| S_tau025 | O_tau025 | -3.676251 | -5.188801 | -3.474724 | 3/3 | -3.676251 | -4.024879 |
| T | O | +13.392703 | +3.326231 | -2.321965 | 3/3 | +3.326231 | +4.842531 |

Diagnostics (no measurement is silently removed):

- T / seed 43: monotone stages; no flagged rate growth or full-target prior failure.
- T / seed 44: monotone stages; no flagged rate growth or full-target prior failure.
- T / seed 45: monotone stages; no flagged rate growth or full-target prior failure.
- O / seed 43: monotone stages; no flagged rate growth or full-target prior failure.
- O / seed 44: monotone stages; no flagged rate growth or full-target prior failure.
- O / seed 45: monotone stages; no flagged rate growth or full-target prior failure.
- S_tau025 / seed 43: monotone stages; no flagged rate growth or full-target prior failure.
- S_tau025 / seed 44: monotone stages; no flagged rate growth or full-target prior failure.
- S_tau025 / seed 45: monotone stages; no flagged rate growth or full-target prior failure.
- O_tau025 / seed 43: monotone stages; no flagged rate growth or full-target prior failure.
- O_tau025 / seed 44: monotone stages; no flagged rate growth or full-target prior failure.
- O_tau025 / seed 45: monotone stages; no flagged rate growth or full-target prior failure.

All native rANS symbol errors are zero. Per-stage marginals were not measured; symbol-stage death is not inferred.
