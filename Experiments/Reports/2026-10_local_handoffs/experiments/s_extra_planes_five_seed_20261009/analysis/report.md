# Practical S extra-plane sweep versus O

INCOMPLETE: {'O': [43], 'S_e0': [], 'S_e1': [], 'S_e2': [], 'S_e3': [], 'S_e6': []}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 3,600,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.
Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
S trains all ordinary plus extra planes, then deploys the three-plane prefix. Sample refinement therefore changes both acquired labels and the fit objective.
Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 3/5 seeds per method by mean full-SI rANS over the same shared distortion interval [-8.52041502175781, -2.8566515446830816] dB.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method and is not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Common-span bpf | Selected | Reason |
|---|---:|---:|---|---|
| O | 43 | 0.473339777745536 | True | retained |

## untrimmed

Full-SI rANS (primary):

```text
                     O
          O     +0.000
```

Native transport:

```text
                     O
          O     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |

## trimmed

Full-SI rANS (primary):

```text

```

Native transport:

```text

```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

| Method | Seed | Sample WMAPE % | Sample prior bpf | Sample rANS bpf | Extra rANS bpf | Sample overhead bpf | Flags |
|---|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
