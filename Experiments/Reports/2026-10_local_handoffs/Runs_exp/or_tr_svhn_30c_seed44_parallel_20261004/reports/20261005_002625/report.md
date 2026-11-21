# Seed-44 OR/Ttemporalrans progress — 2026-10-05T00:26:25+02:00

Both detached services are active and running concurrently. Their latest scheduled health records report live runners and plotters with no error markers. Approximately 10 GiB of host RAM is available; no restart is indicated.

| Method | Start | Recorded / planned | Trained | Frozen | Complete |
|---|---:|---:|---:|---:|---|
| OR | 5 | 300/300 | 30 | 270 | Yes |
| OR | 12 | 54/300 | 30 | 24 | No |
| OR | 20 | 0/300 | 0 | 0 | No |
| Ttemporalrans | 5 | 88/300 | 30 | 58 | No |
| Ttemporalrans | 12 | 0/300 | 0 | 0 | No |
| Ttemporalrans | 20 | 0/300 | 0 | 0 | No |

Unique coverage: 442/1800 client-rounds. The preserved original OR/start5 copy is counted once.

Seed 44, SVHN/ResNet-18, all 30 clients, starts 5/12/20, one trained + nine frozen rounds, current defaults and existing five-slot warm pool. Three binary planes, 2048 rANS lanes, four layers, learning rate 0.0028364098431326932, 140 epochs, maximum eight attempts per quantizer/prior lineage. Trace device remains cuda:0. OR runs on torch GPU 1, Ttemporalrans on torch GPU 0.

Frozen rounds use fixed trained quantizer/prior weights with refreshed target symbols and decoder SI; no refitting. OR uses full/server SI. Ttemporalrans native transport uses temporal SI; full-SI prior/rANS is evaluated separately server-side. Warm-pool and prior model knowledge retain the study assumptions; model payload sizes are separate from these symbol-rate curves.

## Complete-window primary comparison

No complete paired one-trained-plus-nine-frozen window exists yet. Start12, start20 and pooled-start comparisons remain unavailable.

| Row / column | OR | Ttemporalrans |
|---|---:|---:|
| OR | — | — |
| Ttemporalrans | — | — |

The complete-window matrix is unavailable both with all clients and with symmetric exclusions.

## Balanced partial comparison, including trained and frozen curves

Start5, shared complete rounds [5, 6]: 60/300 matched client-rounds per method, all 30 clients. T = trained round5; F = shared completed frozen rounds only; T+F combines them. Other in-progress frozen rows are omitted to keep the same clients and rounds in both curves. These are partial-window diagnostics.

Every cell is an equal-distortion rate change (%) for row versus column; negative favors the row. Reverse directions are recomputed. Each curve averages cumulative stage rates and raw WMAPE first, converts mean WMAPE to dB, then uses piecewise-linear rd_curve_gap over shared distortion range. Cross-phase cells also reflect different target rounds and are diagnostic, not matched protocol effects.

Symmetric whole-window exclusions: none. Retained paired coverage: 60/60; retained clients: 30/30. Exclusion reasons use the union of flags in all observed start5 rows; future unobserved rows cannot yet be screened.

### Full-SI rANS — all clients

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -5.44% | +2.77% | -3.43% | -2.64% | -7.36% |
| Ttemporalrans(T+F) | +5.75% | — | +8.38% | +2.21% | +3.19% | -2.13% |
| OR(T) | -2.69% | -7.73% | — | -5.79% | -5.23% | -9.65% |
| Ttemporalrans(T) | +3.55% | -2.16% | +6.15% | — | +1.02% | -4.23% |
| OR(F) | +2.71% | -3.10% | +5.52% | -1.01% | — | -5.09% |
| Ttemporalrans(F) | +7.95% | +2.18% | +10.69% | +4.42% | +5.36% | — |

### Full-SI rANS — symmetric whole-window exclusions

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -5.44% | +2.77% | -3.43% | -2.64% | -7.36% |
| Ttemporalrans(T+F) | +5.75% | — | +8.38% | +2.21% | +3.19% | -2.13% |
| OR(T) | -2.69% | -7.73% | — | -5.79% | -5.23% | -9.65% |
| Ttemporalrans(T) | +3.55% | -2.16% | +6.15% | — | +1.02% | -4.23% |
| OR(F) | +2.71% | -3.10% | +5.52% | -1.01% | — | -5.09% |
| Ttemporalrans(F) | +7.95% | +2.18% | +10.69% | +4.42% | +5.36% | — |

### Native rANS — all clients

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -8.83% | +2.77% | -7.59% | -2.64% | -10.02% |
| Ttemporalrans(T+F) | +9.69% | — | +12.44% | +1.48% | +7.00% | -1.43% |
| OR(T) | -2.69% | -11.07% | — | -9.88% | -5.23% | -12.26% |
| Ttemporalrans(T) | +8.21% | -1.46% | +10.96% | — | +5.52% | -2.85% |
| OR(F) | +2.71% | -6.54% | +5.52% | -5.23% | — | -7.79% |
| Ttemporalrans(F) | +11.14% | +1.45% | +13.97% | +2.93% | +8.45% | — |

### Native rANS — symmetric whole-window exclusions

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -8.83% | +2.77% | -7.59% | -2.64% | -10.02% |
| Ttemporalrans(T+F) | +9.69% | — | +12.44% | +1.48% | +7.00% | -1.43% |
| OR(T) | -2.69% | -11.07% | — | -9.88% | -5.23% | -12.26% |
| Ttemporalrans(T) | +8.21% | -1.46% | +10.96% | — | +5.52% | -2.85% |
| OR(F) | +2.71% | -6.54% | +5.52% | -5.23% | — | -7.79% |
| Ttemporalrans(F) | +11.14% | +1.45% | +13.97% | +2.93% | +8.45% | — |

## Stage RD tables

Rates are cumulative bits/float. Scalar marginal and fine-tuned prior totals appear only at stage3; missing fields are —. Joint prior is pre-finetuning. Frozen priors reevaluate fixed weights on refreshed symbols/SI.

| Method | Window / phase | N | Stage | Marginal | Joint pre-fit prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| OR | start5 matched T+F | 60 | 1 | — | 0.5448 | — | — | 0.3707 | — | 0.3707 | -3.56 (66.36%) |
| OR | start5 matched T+F | 60 | 2 | — | 0.6332 | — | — | 0.4400 | — | 0.4400 | -4.47 (59.80%) |
| OR | start5 matched T+F | 60 | 3 | 1.3975 | 0.8735 | — | 0.6613 | 0.6673 | — | 0.6673 | -7.84 (40.54%) |
| Ttemporalrans | start5 matched T+F | 60 | 1 | — | 0.7288 | — | — | 0.3755 | 0.3755 | 0.3695 | -2.74 (72.98%) |
| Ttemporalrans | start5 matched T+F | 60 | 2 | — | 0.8201 | — | — | 0.4572 | 0.4572 | 0.4424 | -3.92 (63.69%) |
| Ttemporalrans | start5 matched T+F | 60 | 3 | 1.2699 | 1.0913 | 0.7108 | 0.6830 | 0.7168 | 0.7168 | 0.6889 | -7.92 (40.20%) |
| OR | start5 matched T | 30 | 1 | — | 0.5424 | — | — | 0.3672 | — | 0.3672 | -3.73 (65.06%) |
| OR | start5 matched T | 30 | 2 | — | 0.6290 | — | — | 0.4341 | — | 0.4341 | -4.58 (59.01%) |
| OR | start5 matched T | 30 | 3 | 1.3972 | 0.8653 | — | 0.6521 | 0.6581 | — | 0.6581 | -7.91 (40.21%) |
| Ttemporalrans | start5 matched T | 30 | 1 | — | 0.7296 | — | — | 0.3752 | 0.3752 | 0.3671 | -2.89 (71.67%) |
| Ttemporalrans | start5 matched T | 30 | 2 | — | 0.8196 | — | — | 0.4559 | 0.4559 | 0.4380 | -4.02 (62.93%) |
| Ttemporalrans | start5 matched T | 30 | 3 | 1.2736 | 1.0888 | 0.7080 | 0.6748 | 0.7139 | 0.7139 | 0.6807 | -7.98 (39.89%) |
| OR | start5 matched F | 30 | 1 | — | 0.5473 | — | — | 0.3741 | — | 0.3741 | -3.40 (67.65%) |
| OR | start5 matched F | 30 | 2 | — | 0.6373 | — | — | 0.4459 | — | 0.4459 | -4.35 (60.60%) |
| OR | start5 matched F | 30 | 3 | 1.3977 | 0.8817 | — | 0.6705 | 0.6766 | — | 0.6766 | -7.77 (40.87%) |
| Ttemporalrans | start5 matched F | 30 | 1 | — | 0.7279 | — | — | 0.3758 | 0.3758 | 0.3718 | -2.58 (74.30%) |
| Ttemporalrans | start5 matched F | 30 | 2 | — | 0.8206 | — | — | 0.4585 | 0.4585 | 0.4469 | -3.82 (64.44%) |
| Ttemporalrans | start5 matched F | 30 | 3 | 1.2662 | 1.0939 | 0.7136 | 0.6912 | 0.7196 | 0.7196 | 0.6971 | -7.85 (40.50%) |
| OR | start5 complete all | 300 | 1 | — | 0.5495 | — | — | 0.3758 | — | 0.3758 | -3.29 (68.44%) |
| OR | start5 complete all | 300 | 2 | — | 0.6426 | — | — | 0.4493 | — | 0.4493 | -4.26 (61.22%) |
| OR | start5 complete all | 300 | 3 | 1.3970 | 0.8876 | — | 0.6740 | 0.6800 | — | 0.6800 | -7.74 (41.04%) |
| OR | start5 complete trained | 30 | 1 | — | 0.5424 | — | — | 0.3672 | — | 0.3672 | -3.73 (65.06%) |
| OR | start5 complete trained | 30 | 2 | — | 0.6290 | — | — | 0.4341 | — | 0.4341 | -4.58 (59.01%) |
| OR | start5 complete trained | 30 | 3 | 1.3972 | 0.8653 | — | 0.6521 | 0.6581 | — | 0.6581 | -7.91 (40.21%) |
| OR | start5 complete frozen | 270 | 1 | — | 0.5503 | — | — | 0.3768 | — | 0.3768 | -3.25 (68.81%) |
| OR | start5 complete frozen | 270 | 2 | — | 0.6441 | — | — | 0.4510 | — | 0.4510 | -4.23 (61.47%) |
| OR | start5 complete frozen | 270 | 3 | 1.3970 | 0.8900 | — | 0.6765 | 0.6825 | — | 0.6825 | -7.72 (41.13%) |
| OR | start12 partial all | 54 | 1 | — | 0.6076 | — | — | 0.3784 | — | 0.3784 | -3.29 (68.46%) |
| OR | start12 partial all | 54 | 2 | — | 0.6875 | — | — | 0.4508 | — | 0.4508 | -4.28 (61.09%) |
| OR | start12 partial all | 54 | 3 | 1.3208 | 0.9246 | — | 0.6681 | 0.6741 | — | 0.6741 | -7.68 (41.29%) |
| OR | start12 partial trained | 30 | 1 | — | 0.6181 | — | — | 0.3697 | — | 0.3697 | -3.66 (65.61%) |
| OR | start12 partial trained | 30 | 2 | — | 0.6946 | — | — | 0.4378 | — | 0.4378 | -4.50 (59.60%) |
| OR | start12 partial trained | 30 | 3 | 1.3197 | 0.9266 | — | 0.6501 | 0.6561 | — | 0.6561 | -7.78 (40.85%) |
| OR | start12 partial frozen | 24 | 1 | — | 0.5945 | — | — | 0.3893 | — | 0.3893 | -2.85 (72.03%) |
| OR | start12 partial frozen | 24 | 2 | — | 0.6786 | — | — | 0.4670 | — | 0.4670 | -4.02 (62.95%) |
| OR | start12 partial frozen | 24 | 3 | 1.3221 | 0.9221 | — | 0.6905 | 0.6967 | — | 0.6967 | -7.57 (41.85%) |
| Ttemporalrans | start5 partial all | 88 | 1 | — | 0.7258 | — | — | 0.3754 | 0.3754 | 0.3704 | -2.64 (73.83%) |
| Ttemporalrans | start5 partial all | 88 | 2 | — | 0.8185 | — | — | 0.4582 | 0.4582 | 0.4446 | -3.86 (64.11%) |
| Ttemporalrans | start5 partial all | 88 | 3 | 1.2691 | 1.0902 | 0.7129 | 0.6867 | 0.7188 | 0.7188 | 0.6926 | -7.88 (40.34%) |
| Ttemporalrans | start5 partial trained | 30 | 1 | — | 0.7296 | — | — | 0.3752 | 0.3752 | 0.3671 | -2.89 (71.67%) |
| Ttemporalrans | start5 partial trained | 30 | 2 | — | 0.8196 | — | — | 0.4559 | 0.4559 | 0.4380 | -4.02 (62.93%) |
| Ttemporalrans | start5 partial trained | 30 | 3 | 1.2736 | 1.0888 | 0.7080 | 0.6748 | 0.7139 | 0.7139 | 0.6807 | -7.98 (39.89%) |
| Ttemporalrans | start5 partial frozen | 58 | 1 | — | 0.7239 | — | — | 0.3756 | 0.3756 | 0.3721 | -2.50 (74.95%) |
| Ttemporalrans | start5 partial frozen | 58 | 2 | — | 0.8179 | — | — | 0.4594 | 0.4594 | 0.4481 | -3.78 (64.72%) |
| Ttemporalrans | start5 partial frozen | 58 | 3 | 1.2667 | 1.0909 | 0.7154 | 0.6929 | 0.7213 | 0.7213 | 0.6988 | -7.84 (40.57%) |

Observed dead/blown-stage or symbol-error flags: none. Stage flags use native/full-SI per-stage rANS increments <0.01 or >1.05 bits/float, or nonfinite values. Maximum symbol error rate: 0. All-client and excluded stage results are identical because no clients are flagged.

Mean total rANS overhead is 0.005882 bits/float, already included in rANS columns. Model/setup bytes are separate.

Balanced partial full-SI RD curves (historical artifact: `matched_full_si_rd.png`; omitted from this tree)
