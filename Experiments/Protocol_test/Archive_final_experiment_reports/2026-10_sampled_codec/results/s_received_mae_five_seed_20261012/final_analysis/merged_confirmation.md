# Received-prefix MAE five-seed confirmation

The candidate was freshly fitted for seeds 43–47. It uses normalized-space MAE for acquisition and trains final S from the received ordinary prefix bins with the encoder frozen; normalized MAE is a WMAPE-aligned surrogate, not the exact raw WMAPE objective. Evaluation uses ordinary deployed full-vector coding, and cumulative full-SI rANS charges all sample payload and metadata costs. Sample WMAPE is FYI. O and current-e1 MSE are explicit read-only controls from `s_dedicated_refiner_coldfit_five_seed_20261011`; seed43 O/S_e1 curves match the prior pilot controls exactly. No control fit or sample packet was reused.

Best-three selection is separate per method, scored against the all-five O mean full-SI rANS curve on each method's shared monotone WMAPE-dB span, with no extrapolation. Cohort means average cumulative rates and raw WMAPE before dB conversion. Unrankable curves remain excluded from primary comparisons.

Ranking spans: `{"O": [-6.143485429911042, -3.7935100227445484], "S_e1": [-7.3445580100062235, -5.178371219768593], "S_received_MAE": [-7.3445580100062235, -5.340297766503221]}`

Seed selection: `[{"gap_vs_all_o_percent": -5.423045036161626, "method": "O", "reason": "retained", "retained": true, "seed": 43}, {"gap_vs_all_o_percent": 5.289741401379821, "method": "O", "reason": "worst RD seed", "retained": false, "seed": 44}, {"gap_vs_all_o_percent": 3.1090345665568075, "method": "O", "reason": "worst RD seed", "retained": false, "seed": 45}, {"gap_vs_all_o_percent": -4.44036816398437, "method": "O", "reason": "retained", "retained": true, "seed": 46}, {"gap_vs_all_o_percent": -0.18486100666082345, "method": "O", "reason": "retained", "retained": true, "seed": 47}, {"gap_vs_all_o_percent": 10.651653604650383, "method": "S_e1", "reason": "retained", "retained": true, "seed": 43}, {"gap_vs_all_o_percent": 12.338064354115515, "method": "S_e1", "reason": "retained", "retained": true, "seed": 44}, {"gap_vs_all_o_percent": 23.051142458342056, "method": "S_e1", "reason": "worst RD seed", "retained": false, "seed": 45}, {"gap_vs_all_o_percent": 11.17747078406654, "method": "S_e1", "reason": "retained", "retained": true, "seed": 46}, {"gap_vs_all_o_percent": 19.54758438951982, "method": "S_e1", "reason": "worst RD seed", "retained": false, "seed": 47}, {"gap_vs_all_o_percent": 7.1654657523893945, "method": "S_received_MAE", "reason": "worst RD seed", "retained": false, "seed": 43}, {"gap_vs_all_o_percent": 6.564219892868153, "method": "S_received_MAE", "reason": "retained", "retained": true, "seed": 44}, {"gap_vs_all_o_percent": 6.548049122833441, "method": "S_received_MAE", "reason": "retained", "retained": true, "seed": 45}, {"gap_vs_all_o_percent": 8.009963037316856, "method": "S_received_MAE", "reason": "worst RD seed", "retained": false, "seed": 46}, {"gap_vs_all_o_percent": 6.797430393020156, "method": "S_received_MAE", "reason": "retained", "retained": true, "seed": 47}]`

## untrimmed directed matrix

```text
                     O       S_e1 S_received_MAE
          O     +0.000    -13.252     -6.556
       S_e1    +15.277     +0.000     +6.538
S_received_MAE     +7.017     -6.137     +0.000
```

| Method | WMAPE % mean by stage | Full-SI rANS cumulative b/float | SI-prior cumulative b/float | Joint-prior cumulative b/float | Marginal b/float |
|---|---|---|---|---|---:|
| O | 67.379236/57.470689/42.931108 | 0.320513/0.429816/0.624057 | 0.315372/0.424482/0.618361 | 0.336600/0.459648/0.672968 | 1.332573 |
| S_e1 | 56.655634/51.890947/37.109633 | 0.503127/0.594940/0.763283 | 0.493554/0.585174/0.753136 | 0.498884/0.625860/0.811092 | 1.754012 |
| S_received_MAE | 54.697115/48.132032/34.805104 | 0.508785/0.586953/0.769666 | 0.499322/0.577304/0.759565 | 0.500782/0.580063/0.763593 | 1.979096 |

## trimmed directed matrix

```text
                     O       S_e1 S_received_MAE
          O     +0.000    -11.461     -7.587
       S_e1    +12.945     +0.000     +3.659
S_received_MAE     +8.210     -3.530     +0.000
```

| Method | WMAPE % mean by stage | Full-SI rANS cumulative b/float | SI-prior cumulative b/float | Joint-prior cumulative b/float | Marginal b/float |
|---|---|---|---|---|---:|
| O | 68.741036/58.757216/40.915694 | 0.290949/0.399170/0.648230 | 0.285901/0.393929/0.642499 | 0.292310/0.413419/0.677713 | 1.481469 |
| S_e1 | 56.211137/50.180296/36.888507 | 0.505044/0.588137/0.754322 | 0.495466/0.578366/0.744217 | 0.500311/0.608613/0.787856 | 1.777743 |
| S_received_MAE | 54.522635/48.118562/34.840743 | 0.507502/0.585645/0.768307 | 0.498035/0.576008/0.758244 | 0.499528/0.578717/0.762288 | 1.981960 |

## Candidate sample diagnostics

| Seed | Sample WMAPE % | Sample prior/rANS b/float | Sample overhead b/float | Metadata MiB | Full-SI rANS cumulative b/float | WMAPE % by stage |
|---:|---:|---:|---:|---:|---|---|
| 43 | 33.469236 | 0.259032/0.263488 | 0.005882 | 0.000960 | 0.510694/0.588958/0.771625 | 54.795710/47.957829/34.649901 |
| 44 | 33.815308 | 0.253513/0.258102 | 0.005882 | 0.000961 | 0.505257/0.583435/0.765964 | 54.781695/48.225852/34.809362 |
| 45 | 33.521968 | 0.260664/0.264531 | 0.005882 | 0.000961 | 0.511799/0.589988/0.772777 | 54.073579/47.759777/34.714194 |
| 46 | 33.357446 | 0.259169/0.263712 | 0.005882 | 0.000961 | 0.510726/0.588872/0.771782 | 55.121961/48.346643/34.853392 |
| 47 | 33.979818 | 0.253526/0.258290 | 0.005882 | 0.000960 | 0.505451/0.583512/0.766182 | 54.712632/48.370058/34.998672 |

all five sample means: WMAPE 33.628755%; prior/rANS 0.257181/0.261625 b/float; overhead 0.005882 b/float; metadata 0.000961 MiB.

retained best three sample means: WMAPE 33.772364%; prior/rANS 0.255901/0.260308 b/float; overhead 0.005882 b/float; metadata 0.000961 MiB.
