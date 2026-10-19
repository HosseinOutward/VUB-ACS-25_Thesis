# Seed-43 full-vector RD comparison

Round 5, client 0, fit seed 43; one trained target and no frozen rounds. With and without symmetric client exclusions is identical: no exclusions, 1/1 retained.
O assumes the decoder has its retained starting model. O and final S priors are fine-tuned on the full target by the measured sweep. A full-vector acquisition-prefix prior uses the model trained on baseline client 1 and stays frozen for current client 0; it is reported as joint/frozen, with no prior refit.
Full-SI rANS is primary. Measured coder rates include stream framing; sample metadata size is listed separately and is not distributed across stages. Model weights are excluded.

## Equal-distortion rate changes (%)

Complete directed matrices; row versus column, negative favors the row. Each reverse entry is recomputed. A one-point full-vector S final output has no RD gap.

### Full-SI rANS


```text
                     O S full final S full acquisition   S n=3.6M
          O     +0.000          —    -15.462     -8.212
S full final          —          —          —          —
S full acquisition    +18.290          —     +0.000     +3.879
   S n=3.6M     +8.947          —     -3.734     +0.000
```

### Native transport


```text
                     O S full final S full acquisition   S n=3.6M
          O     +0.000          —    -15.462     -8.212
S full final          —          —          —          —
S full acquisition    +18.290          —     +0.000     +3.879
   S n=3.6M     +8.947          —     -3.734     +0.000
```

## Stage RD measurements

Rates are cumulative bits per full-gradient float. Scalar marginal and full-SI prior totals appear only at the final measured stage when stage rates are unavailable. Acquisition uses its frozen prior in the joint/pre-fit column; other prior-fit columns are unavailable.

| Method | Stage | Marginal | Joint/pre-fit or frozen prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S full final | 3 | 2.374168 | 0.805203 | — | 0.805203 | 0.809880 | — | 0.809880 | -9.511049 (33.453961%) |
| S full acquisition | 1 | — | 0.366520 | — | — | 0.372292 | — | 0.372292 | -3.093789 (70.034263%) |
| S full acquisition | 2 | — | 0.490296 | — | — | 0.496130 | — | 0.496130 | -4.631368 (58.672093%) |
| S full acquisition | 3 | — | 0.765840 | — | — | 0.771315 | — | 0.771315 | -8.779111 (36.395230%) |
| S full acquisition | 4 | — | 0.805203 | — | — | 0.809880 | — | 0.809880 | -9.511049 (33.453961%) |
| S n=3.6M | 1 | — | 0.502664 | — | 0.501256 | 0.510694 | — | 0.510694 | -5.225069 (54.795710%) |
| S n=3.6M | 2 | — | 0.582264 | — | 0.579282 | 0.588958 | — | 0.588958 | -6.382810 (47.957829%) |
| S n=3.6M | 3 | 1.974444 | 0.765804 | — | 0.761520 | 0.771625 | — | 0.771625 | -9.205960 (34.649901%) |

## Acquisition packet and metadata

The complete serialized sample packet is measured directly and kept separate from the symbol-stream rates. Metadata-only size is also shown; no per-stage allocation is inferred.

| Method | Sample packet bytes | Packet bits/full float | Metadata MiB | Metadata bits/full float |
|---|---:|---:|---:|---:|
| S full final | 1133153.000000 | 0.810724 | 0.000957 | 0.000718 |
| S full acquisition | 1133153.000000 | 0.810724 | 0.000957 | 0.000718 |
| S n=3.6M | 369248.000000 | 0.264182 | 0.000960 | 0.000720 |
