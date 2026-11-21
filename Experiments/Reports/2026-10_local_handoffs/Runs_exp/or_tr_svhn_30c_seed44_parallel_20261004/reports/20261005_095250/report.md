# Seed-44 OR/Ttemporalrans progress — 2026-10-05T09:52:50+02:00

Both detached services are active and running concurrently. Their latest scheduled health records report live runners and plotters with no error markers. Approximately 10 GiB of host RAM is available; no restart is indicated.

| Method | Start | Recorded / planned | Trained | Frozen | Complete |
|---|---:|---:|---:|---:|---|
| OR | 5 | 300/300 | 30 | 270 | Yes |
| OR | 12 | 300/300 | 30 | 270 | Yes |
| OR | 20 | 97/300 | 30 | 67 | No |
| Ttemporalrans | 5 | 300/300 | 30 | 270 | Yes |
| Ttemporalrans | 12 | 152/300 | 30 | 122 | No |
| Ttemporalrans | 20 | 0/300 | 0 | 0 | No |

Unique coverage: 1149/1800 client-rounds. The preserved original OR/start5 copy is counted once.

Seed 44, SVHN/ResNet-18, all 30 clients, starts 5/12/20, one trained + nine frozen rounds, current defaults and existing five-slot warm pool. Three binary planes, 2048 rANS lanes, four layers, learning rate 0.0028364098431326932, 140 epochs, maximum eight attempts per quantizer/prior lineage. Trace device remains cuda:0. OR runs on torch GPU 1, Ttemporalrans on torch GPU 0.

Frozen rounds use fixed trained quantizer/prior weights with refreshed target symbols and decoder SI; no refitting. OR uses full/server SI. Ttemporalrans native transport uses temporal SI; full-SI prior/rANS is evaluated separately server-side. Warm-pool and prior model knowledge retain the study assumptions; model payload sizes are separate from these symbol-rate curves.

## Matched comparisons, including trained and frozen curves

Complete paired starts: [5]. Shared full-client rounds by start: {5: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14], 12: [12, 13, 14, 15, 16]}. Only full 30-client rounds enter matched curves; in-progress partial rounds are preserved in the snapshot and available-case tables. All-three-start pooled comparison remains pending.

Every cell is an equal-distortion rate change (%) for row versus column; negative favors the row. Reverse directions are recomputed. Each curve averages cumulative stage rates and raw WMAPE first, converts mean WMAPE to dB, then uses piecewise-linear rd_curve_gap over shared distortion range. Cross-phase cells also reflect different target rounds and are diagnostic, not matched protocol effects.

Symmetric whole-window exclusions (start, client): [(5, 15), (5, 28), (12, 3), (12, 21), (12, 27), (20, 0)]. Exclusion reasons are in stage_flags.csv, using the union across both methods within each observed start window. Unobserved rows cannot yet be screened.

### start5 complete

300 matched client-rounds per method. T = trained round(s); F = frozen rounds [6, 7, 8, 9, 10, 11, 12, 13, 14]; T+F = combined. Retained paired observations: 280/300; retained client placements: 28/30.

#### Full-SI rANS — all clients

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -12.84% | +7.09% | +0.41% | -0.75% | -14.11% |
| Ttemporalrans(T+F) | +14.73% | — | +22.05% | +15.64% | +13.96% | -1.52% |
| OR(T) | -6.62% | -18.07% | — | -5.79% | -7.30% | -19.25% |
| Ttemporalrans(T) | -0.41% | -13.52% | +6.15% | — | -1.11% | -14.80% |
| OR(F) | +0.75% | -12.25% | +7.88% | +1.12% | — | -13.54% |
| Ttemporalrans(F) | +16.43% | +1.54% | +23.84% | +17.37% | +15.66% | — |

#### Full-SI rANS — symmetric whole-window exclusions

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -6.87% | +7.05% | +0.79% | -0.74% | -7.65% |
| Ttemporalrans(T+F) | +7.37% | — | +14.37% | +8.49% | +6.64% | -0.88% |
| OR(T) | -6.59% | -12.56% | — | -5.42% | -7.26% | -13.29% |
| Ttemporalrans(T) | -0.79% | -7.82% | +5.73% | — | -1.48% | -8.60% |
| OR(F) | +0.75% | -6.23% | +7.83% | +1.51% | — | -7.02% |
| Ttemporalrans(F) | +8.28% | +0.88% | +15.33% | +9.41% | +7.54% | — |

#### Native rANS — all clients

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -18.61% | +7.09% | -3.85% | -0.75% | -19.98% |
| Ttemporalrans(T+F) | +22.86% | — | +30.64% | +18.75% | +22.04% | -1.77% |
| OR(T) | -6.62% | -23.45% | — | -9.88% | -7.30% | -24.73% |
| Ttemporalrans(T) | +4.00% | -15.79% | +10.96% | — | +3.26% | -17.24% |
| OR(F) | +0.75% | -18.06% | +7.88% | -3.15% | — | -19.45% |
| Ttemporalrans(F) | +24.97% | +1.81% | +32.85% | +20.83% | +24.14% | — |

#### Native rANS — symmetric whole-window exclusions

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -9.67% | +7.05% | -3.54% | -0.74% | -10.29% |
| Ttemporalrans(T+F) | +10.70% | — | +17.96% | +7.11% | +9.94% | -0.74% |
| OR(T) | -6.59% | -15.22% | — | -9.58% | -7.26% | -15.80% |
| Ttemporalrans(T) | +3.67% | -6.64% | +10.60% | — | +2.93% | -7.29% |
| OR(F) | +0.75% | -9.04% | +7.83% | -2.85% | — | -9.67% |
| Ttemporalrans(F) | +11.47% | +0.75% | +18.77% | +7.86% | +10.70% | — |

### start12 partial

150 matched client-rounds per method. T = trained round(s); F = frozen rounds [13, 14, 15, 16]; T+F = combined. Retained paired observations: 135/150; retained client placements: 27/30.

#### Full-SI rANS — all clients

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -2.55% | +8.15% | +2.83% | -1.89% | -3.79% |
| Ttemporalrans(T+F) | +2.61% | — | +10.75% | +5.75% | +0.72% | -1.37% |
| OR(T) | -7.54% | -9.71% | — | -4.84% | -9.24% | -10.85% |
| Ttemporalrans(T) | -2.75% | -5.44% | +5.08% | — | -4.58% | -6.69% |
| OR(F) | +1.93% | -0.72% | +10.18% | +4.80% | — | -2.00% |
| Ttemporalrans(F) | +3.94% | +1.39% | +12.18% | +7.16% | +2.04% | — |

#### Full-SI rANS — symmetric whole-window exclusions

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -5.20% | +6.11% | +0.03% | -1.45% | -6.41% |
| Ttemporalrans(T+F) | +5.49% | — | +11.60% | +5.72% | +4.04% | -1.36% |
| OR(T) | -5.76% | -10.39% | — | -5.57% | -7.08% | -11.53% |
| Ttemporalrans(T) | -0.03% | -5.41% | +5.89% | — | -1.44% | -6.65% |
| OR(F) | +1.47% | -3.88% | +7.62% | +1.46% | — | -5.12% |
| Ttemporalrans(F) | +6.85% | +1.38% | +13.03% | +7.12% | +5.39% | — |

#### Native rANS — all clients

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -4.23% | +8.15% | -0.59% | -1.89% | -5.07% |
| Ttemporalrans(T+F) | +4.41% | — | +12.75% | +4.10% | +2.48% | -0.99% |
| OR(T) | -7.54% | -11.31% | — | -8.08% | -9.24% | -12.07% |
| Ttemporalrans(T) | +0.59% | -3.94% | +8.79% | — | -1.32% | -4.83% |
| OR(F) | +1.93% | -2.42% | +10.18% | +1.34% | — | -3.28% |
| Ttemporalrans(F) | +5.34% | +1.00% | +13.73% | +5.08% | +3.39% | — |

#### Native rANS — symmetric whole-window exclusions

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -6.77% | +6.11% | -3.22% | -1.45% | -7.59% |
| Ttemporalrans(T+F) | +7.26% | — | +13.53% | +4.08% | +5.77% | -0.99% |
| OR(T) | -5.76% | -11.92% | — | -8.71% | -7.08% | -12.68% |
| Ttemporalrans(T) | +3.33% | -3.92% | +9.55% | — | +1.85% | -4.81% |
| OR(F) | +1.47% | -5.46% | +7.62% | -1.81% | — | -6.30% |
| Ttemporalrans(F) | +8.22% | +1.00% | +14.52% | +5.05% | +6.72% | — |

### pooled complete starts 5

300 matched client-rounds per method. T = trained round(s); F = frozen rounds [6, 7, 8, 9, 10, 11, 12, 13, 14]; T+F = combined. Retained paired observations: 280/300; retained client placements: 28/30.

#### Full-SI rANS — all clients

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -12.84% | +7.09% | +0.41% | -0.75% | -14.11% |
| Ttemporalrans(T+F) | +14.73% | — | +22.05% | +15.64% | +13.96% | -1.52% |
| OR(T) | -6.62% | -18.07% | — | -5.79% | -7.30% | -19.25% |
| Ttemporalrans(T) | -0.41% | -13.52% | +6.15% | — | -1.11% | -14.80% |
| OR(F) | +0.75% | -12.25% | +7.88% | +1.12% | — | -13.54% |
| Ttemporalrans(F) | +16.43% | +1.54% | +23.84% | +17.37% | +15.66% | — |

#### Full-SI rANS — symmetric whole-window exclusions

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -6.87% | +7.05% | +0.79% | -0.74% | -7.65% |
| Ttemporalrans(T+F) | +7.37% | — | +14.37% | +8.49% | +6.64% | -0.88% |
| OR(T) | -6.59% | -12.56% | — | -5.42% | -7.26% | -13.29% |
| Ttemporalrans(T) | -0.79% | -7.82% | +5.73% | — | -1.48% | -8.60% |
| OR(F) | +0.75% | -6.23% | +7.83% | +1.51% | — | -7.02% |
| Ttemporalrans(F) | +8.28% | +0.88% | +15.33% | +9.41% | +7.54% | — |

#### Native rANS — all clients

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -18.61% | +7.09% | -3.85% | -0.75% | -19.98% |
| Ttemporalrans(T+F) | +22.86% | — | +30.64% | +18.75% | +22.04% | -1.77% |
| OR(T) | -6.62% | -23.45% | — | -9.88% | -7.30% | -24.73% |
| Ttemporalrans(T) | +4.00% | -15.79% | +10.96% | — | +3.26% | -17.24% |
| OR(F) | +0.75% | -18.06% | +7.88% | -3.15% | — | -19.45% |
| Ttemporalrans(F) | +24.97% | +1.81% | +32.85% | +20.83% | +24.14% | — |

#### Native rANS — symmetric whole-window exclusions

| Row / column | OR(T+F) | Ttemporalrans(T+F) | OR(T) | Ttemporalrans(T) | OR(F) | Ttemporalrans(F) |
|---|---:|---:|---:|---:|---:|---:|
| OR(T+F) | — | -9.67% | +7.05% | -3.54% | -0.74% | -10.29% |
| Ttemporalrans(T+F) | +10.70% | — | +17.96% | +7.11% | +9.94% | -0.74% |
| OR(T) | -6.59% | -15.22% | — | -9.58% | -7.26% | -15.80% |
| Ttemporalrans(T) | +3.67% | -6.64% | +10.60% | — | +2.93% | -7.29% |
| OR(F) | +0.75% | -9.04% | +7.83% | -2.85% | — | -9.67% |
| Ttemporalrans(F) | +11.47% | +0.75% | +18.77% | +7.86% | +10.70% | — |

## Stage RD tables

Rates are cumulative bits/float. Scalar marginal and fine-tuned prior totals appear only at stage3; missing fields are —. Joint prior is pre-finetuning. Frozen priors reevaluate fixed weights on refreshed symbols/SI.

| Method | Window / phase | N | Stage | Marginal | Joint pre-fit prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| OR | start5 complete matched T+F | 300 | 1 | — | 0.5495 | — | — | 0.3758 | — | 0.3758 | -3.29 (68.44%) |
| OR | start5 complete matched T+F | 300 | 2 | — | 0.6426 | — | — | 0.4493 | — | 0.4493 | -4.26 (61.22%) |
| OR | start5 complete matched T+F | 300 | 3 | 1.3970 | 0.8876 | — | 0.6740 | 0.6800 | — | 0.6800 | -7.74 (41.04%) |
| Ttemporalrans | start5 complete matched T+F | 300 | 1 | — | 0.7301 | — | — | 0.4398 | 0.4398 | 0.4104 | -2.06 (78.93%) |
| Ttemporalrans | start5 complete matched T+F | 300 | 2 | — | 0.8240 | — | — | 0.5253 | 0.5253 | 0.4878 | -3.49 (66.92%) |
| Ttemporalrans | start5 complete matched T+F | 300 | 3 | 1.2724 | 1.0933 | 0.7818 | 0.7326 | 0.7879 | 0.7879 | 0.7387 | -7.67 (41.34%) |
| OR | start5 complete matched T | 30 | 1 | — | 0.5424 | — | — | 0.3672 | — | 0.3672 | -3.73 (65.06%) |
| OR | start5 complete matched T | 30 | 2 | — | 0.6290 | — | — | 0.4341 | — | 0.4341 | -4.58 (59.01%) |
| OR | start5 complete matched T | 30 | 3 | 1.3972 | 0.8653 | — | 0.6521 | 0.6581 | — | 0.6581 | -7.91 (40.21%) |
| Ttemporalrans | start5 complete matched T | 30 | 1 | — | 0.7296 | — | — | 0.3752 | 0.3752 | 0.3671 | -2.89 (71.67%) |
| Ttemporalrans | start5 complete matched T | 30 | 2 | — | 0.8196 | — | — | 0.4559 | 0.4559 | 0.4380 | -4.02 (62.93%) |
| Ttemporalrans | start5 complete matched T | 30 | 3 | 1.2736 | 1.0888 | 0.7080 | 0.6748 | 0.7139 | 0.7139 | 0.6807 | -7.98 (39.89%) |
| OR | start5 complete matched F | 270 | 1 | — | 0.5503 | — | — | 0.3768 | — | 0.3768 | -3.25 (68.81%) |
| OR | start5 complete matched F | 270 | 2 | — | 0.6441 | — | — | 0.4510 | — | 0.4510 | -4.23 (61.47%) |
| OR | start5 complete matched F | 270 | 3 | 1.3970 | 0.8900 | — | 0.6765 | 0.6825 | — | 0.6825 | -7.72 (41.13%) |
| Ttemporalrans | start5 complete matched F | 270 | 1 | — | 0.7302 | — | — | 0.4470 | 0.4470 | 0.4152 | -1.97 (79.74%) |
| Ttemporalrans | start5 complete matched F | 270 | 2 | — | 0.8245 | — | — | 0.5330 | 0.5330 | 0.4933 | -3.43 (67.37%) |
| Ttemporalrans | start5 complete matched F | 270 | 3 | 1.2723 | 1.0937 | 0.7900 | 0.7390 | 0.7961 | 0.7961 | 0.7452 | -7.64 (41.50%) |
| OR | start5 complete matched excluded T+F | 280 | 1 | — | 0.5447 | — | — | 0.3763 | — | 0.3763 | -3.29 (68.46%) |
| OR | start5 complete matched excluded T+F | 280 | 2 | — | 0.6396 | — | — | 0.4511 | — | 0.4511 | -4.28 (61.09%) |
| OR | start5 complete matched excluded T+F | 280 | 3 | 1.4141 | 0.8847 | — | 0.6764 | 0.6824 | — | 0.6824 | -7.77 (40.89%) |
| Ttemporalrans | start5 complete matched excluded T+F | 280 | 1 | — | 0.7146 | — | — | 0.3762 | 0.3762 | 0.3723 | -2.06 (78.93%) |
| Ttemporalrans | start5 complete matched excluded T+F | 280 | 2 | — | 0.8086 | — | — | 0.4620 | 0.4620 | 0.4499 | -3.51 (66.79%) |
| Ttemporalrans | start5 complete matched excluded T+F | 280 | 3 | 1.2614 | 1.0788 | 0.7200 | 0.6962 | 0.7256 | 0.7256 | 0.7018 | -7.69 (41.26%) |
| OR | start5 complete matched excluded T | 28 | 1 | — | 0.5377 | — | — | 0.3676 | — | 0.3676 | -3.73 (65.07%) |
| OR | start5 complete matched excluded T | 28 | 2 | — | 0.6266 | — | — | 0.4358 | — | 0.4358 | -4.60 (58.90%) |
| OR | start5 complete matched excluded T | 28 | 3 | 1.4144 | 0.8638 | — | 0.6547 | 0.6607 | — | 0.6607 | -7.95 (40.06%) |
| Ttemporalrans | start5 complete matched excluded T | 28 | 1 | — | 0.7157 | — | — | 0.3742 | 0.3742 | 0.3660 | -2.90 (71.60%) |
| Ttemporalrans | start5 complete matched excluded T | 28 | 2 | — | 0.8060 | — | — | 0.4554 | 0.4554 | 0.4371 | -4.04 (62.81%) |
| Ttemporalrans | start5 complete matched excluded T | 28 | 3 | 1.2604 | 1.0764 | 0.7086 | 0.6750 | 0.7146 | 0.7146 | 0.6809 | -8.00 (39.81%) |
| OR | start5 complete matched excluded F | 252 | 1 | — | 0.5455 | — | — | 0.3772 | — | 0.3772 | -3.24 (68.83%) |
| OR | start5 complete matched excluded F | 252 | 2 | — | 0.6411 | — | — | 0.4527 | — | 0.4527 | -4.25 (61.34%) |
| OR | start5 complete matched excluded F | 252 | 3 | 1.4141 | 0.8870 | — | 0.6789 | 0.6849 | — | 0.6849 | -7.75 (40.98%) |
| Ttemporalrans | start5 complete matched excluded F | 252 | 1 | — | 0.7145 | — | — | 0.3764 | 0.3764 | 0.3730 | -1.97 (79.74%) |
| Ttemporalrans | start5 complete matched excluded F | 252 | 2 | — | 0.8089 | — | — | 0.4627 | 0.4627 | 0.4513 | -3.45 (67.23%) |
| Ttemporalrans | start5 complete matched excluded F | 252 | 3 | 1.2615 | 1.0791 | 0.7213 | 0.6985 | 0.7269 | 0.7269 | 0.7041 | -7.66 (41.42%) |
| OR | start12 partial matched T+F | 150 | 1 | — | 0.6162 | — | — | 0.3860 | — | 0.3860 | -3.24 (68.87%) |
| OR | start12 partial matched T+F | 150 | 2 | — | 0.7014 | — | — | 0.4612 | — | 0.4612 | -4.24 (61.38%) |
| OR | start12 partial matched T+F | 150 | 3 | 1.3124 | 0.9506 | — | 0.6837 | 0.6896 | — | 0.6896 | -7.66 (41.42%) |
| Ttemporalrans | start12 partial matched T+F | 150 | 1 | — | 0.5855 | — | — | 0.3648 | 0.3648 | 0.3648 | -2.24 (77.29%) |
| Ttemporalrans | start12 partial matched T+F | 150 | 2 | — | 0.6891 | — | — | 0.4540 | 0.4540 | 0.4475 | -3.76 (64.89%) |
| Ttemporalrans | start12 partial matched T+F | 150 | 3 | 1.2376 | 0.9345 | 0.6786 | 0.6648 | 0.6846 | 0.6846 | 0.6708 | -7.31 (43.11%) |
| OR | start12 partial matched T | 30 | 1 | — | 0.6181 | — | — | 0.3697 | — | 0.3697 | -3.66 (65.61%) |
| OR | start12 partial matched T | 30 | 2 | — | 0.6946 | — | — | 0.4378 | — | 0.4378 | -4.50 (59.60%) |
| OR | start12 partial matched T | 30 | 3 | 1.3197 | 0.9266 | — | 0.6501 | 0.6561 | — | 0.6561 | -7.78 (40.85%) |
| Ttemporalrans | start12 partial matched T | 30 | 1 | — | 0.5840 | — | — | 0.3630 | 0.3630 | 0.3586 | -2.77 (72.71%) |
| Ttemporalrans | start12 partial matched T | 30 | 2 | — | 0.6811 | — | — | 0.4475 | 0.4475 | 0.4339 | -3.98 (63.25%) |
| Ttemporalrans | start12 partial matched T | 30 | 3 | 1.2410 | 0.9187 | 0.6672 | 0.6421 | 0.6731 | 0.6731 | 0.6481 | -7.40 (42.64%) |
| OR | start12 partial matched F | 120 | 1 | — | 0.6157 | — | — | 0.3901 | — | 0.3901 | -3.14 (69.68%) |
| OR | start12 partial matched F | 120 | 2 | — | 0.7031 | — | — | 0.4671 | — | 0.4671 | -4.18 (61.83%) |
| OR | start12 partial matched F | 120 | 3 | 1.3105 | 0.9567 | — | 0.6921 | 0.6979 | — | 0.6979 | -7.63 (41.56%) |
| Ttemporalrans | start12 partial matched F | 120 | 1 | — | 0.5859 | — | — | 0.3652 | 0.3652 | 0.3664 | -2.11 (78.43%) |
| Ttemporalrans | start12 partial matched F | 120 | 2 | — | 0.6911 | — | — | 0.4556 | 0.4556 | 0.4509 | -3.70 (65.30%) |
| Ttemporalrans | start12 partial matched F | 120 | 3 | 1.2367 | 0.9385 | 0.6814 | 0.6705 | 0.6875 | 0.6875 | 0.6765 | -7.29 (43.22%) |
| OR | start12 partial matched excluded T+F | 135 | 1 | — | 0.5857 | — | — | 0.3733 | — | 0.3733 | -3.22 (69.00%) |
| OR | start12 partial matched excluded T+F | 135 | 2 | — | 0.6704 | — | — | 0.4481 | — | 0.4481 | -4.23 (61.46%) |
| OR | start12 partial matched excluded T+F | 135 | 3 | 1.2951 | 0.9179 | — | 0.6690 | 0.6749 | — | 0.6749 | -7.62 (41.57%) |
| Ttemporalrans | start12 partial matched excluded T+F | 135 | 1 | — | 0.5989 | — | — | 0.3668 | 0.3668 | 0.3670 | -2.23 (77.39%) |
| Ttemporalrans | start12 partial matched excluded T+F | 135 | 2 | — | 0.7006 | — | — | 0.4550 | 0.4550 | 0.4488 | -3.74 (64.99%) |
| Ttemporalrans | start12 partial matched excluded T+F | 135 | 3 | 1.2220 | 0.9405 | 0.6758 | 0.6624 | 0.6818 | 0.6818 | 0.6685 | -7.25 (43.41%) |
| OR | start12 partial matched excluded T | 27 | 1 | — | 0.5790 | — | — | 0.3673 | — | 0.3673 | -3.65 (65.71%) |
| OR | start12 partial matched excluded T | 27 | 2 | — | 0.6556 | — | — | 0.4351 | — | 0.4351 | -4.49 (59.67%) |
| OR | start12 partial matched excluded T | 27 | 3 | 1.2942 | 0.8871 | — | 0.6463 | 0.6523 | — | 0.6523 | -7.74 (41.01%) |
| Ttemporalrans | start12 partial matched excluded T | 27 | 1 | — | 0.5983 | — | — | 0.3651 | 0.3651 | 0.3609 | -2.76 (72.78%) |
| Ttemporalrans | start12 partial matched excluded T | 27 | 2 | — | 0.6946 | — | — | 0.4489 | 0.4489 | 0.4356 | -3.97 (63.31%) |
| Ttemporalrans | start12 partial matched excluded T | 27 | 3 | 1.2261 | 0.9278 | 0.6650 | 0.6404 | 0.6709 | 0.6709 | 0.6464 | -7.35 (42.90%) |
| OR | start12 partial matched excluded F | 108 | 1 | — | 0.5873 | — | — | 0.3748 | — | 0.3748 | -3.12 (69.82%) |
| OR | start12 partial matched excluded F | 108 | 2 | — | 0.6741 | — | — | 0.4514 | — | 0.4514 | -4.17 (61.90%) |
| OR | start12 partial matched excluded F | 108 | 3 | 1.2953 | 0.9256 | — | 0.6746 | 0.6805 | — | 0.6805 | -7.60 (41.71%) |
| Ttemporalrans | start12 partial matched excluded F | 108 | 1 | — | 0.5990 | — | — | 0.3672 | 0.3672 | 0.3685 | -2.10 (78.54%) |
| Ttemporalrans | start12 partial matched excluded F | 108 | 2 | — | 0.7021 | — | — | 0.4565 | 0.4565 | 0.4521 | -3.69 (65.41%) |
| Ttemporalrans | start12 partial matched excluded F | 108 | 3 | 1.2209 | 0.9437 | 0.6784 | 0.6679 | 0.6846 | 0.6846 | 0.6741 | -7.22 (43.53%) |
| OR | pooled complete starts 5 matched T+F | 300 | 1 | — | 0.5495 | — | — | 0.3758 | — | 0.3758 | -3.29 (68.44%) |
| OR | pooled complete starts 5 matched T+F | 300 | 2 | — | 0.6426 | — | — | 0.4493 | — | 0.4493 | -4.26 (61.22%) |
| OR | pooled complete starts 5 matched T+F | 300 | 3 | 1.3970 | 0.8876 | — | 0.6740 | 0.6800 | — | 0.6800 | -7.74 (41.04%) |
| Ttemporalrans | pooled complete starts 5 matched T+F | 300 | 1 | — | 0.7301 | — | — | 0.4398 | 0.4398 | 0.4104 | -2.06 (78.93%) |
| Ttemporalrans | pooled complete starts 5 matched T+F | 300 | 2 | — | 0.8240 | — | — | 0.5253 | 0.5253 | 0.4878 | -3.49 (66.92%) |
| Ttemporalrans | pooled complete starts 5 matched T+F | 300 | 3 | 1.2724 | 1.0933 | 0.7818 | 0.7326 | 0.7879 | 0.7879 | 0.7387 | -7.67 (41.34%) |
| OR | pooled complete starts 5 matched T | 30 | 1 | — | 0.5424 | — | — | 0.3672 | — | 0.3672 | -3.73 (65.06%) |
| OR | pooled complete starts 5 matched T | 30 | 2 | — | 0.6290 | — | — | 0.4341 | — | 0.4341 | -4.58 (59.01%) |
| OR | pooled complete starts 5 matched T | 30 | 3 | 1.3972 | 0.8653 | — | 0.6521 | 0.6581 | — | 0.6581 | -7.91 (40.21%) |
| Ttemporalrans | pooled complete starts 5 matched T | 30 | 1 | — | 0.7296 | — | — | 0.3752 | 0.3752 | 0.3671 | -2.89 (71.67%) |
| Ttemporalrans | pooled complete starts 5 matched T | 30 | 2 | — | 0.8196 | — | — | 0.4559 | 0.4559 | 0.4380 | -4.02 (62.93%) |
| Ttemporalrans | pooled complete starts 5 matched T | 30 | 3 | 1.2736 | 1.0888 | 0.7080 | 0.6748 | 0.7139 | 0.7139 | 0.6807 | -7.98 (39.89%) |
| OR | pooled complete starts 5 matched F | 270 | 1 | — | 0.5503 | — | — | 0.3768 | — | 0.3768 | -3.25 (68.81%) |
| OR | pooled complete starts 5 matched F | 270 | 2 | — | 0.6441 | — | — | 0.4510 | — | 0.4510 | -4.23 (61.47%) |
| OR | pooled complete starts 5 matched F | 270 | 3 | 1.3970 | 0.8900 | — | 0.6765 | 0.6825 | — | 0.6825 | -7.72 (41.13%) |
| Ttemporalrans | pooled complete starts 5 matched F | 270 | 1 | — | 0.7302 | — | — | 0.4470 | 0.4470 | 0.4152 | -1.97 (79.74%) |
| Ttemporalrans | pooled complete starts 5 matched F | 270 | 2 | — | 0.8245 | — | — | 0.5330 | 0.5330 | 0.4933 | -3.43 (67.37%) |
| Ttemporalrans | pooled complete starts 5 matched F | 270 | 3 | 1.2723 | 1.0937 | 0.7900 | 0.7390 | 0.7961 | 0.7961 | 0.7452 | -7.64 (41.50%) |
| OR | pooled complete starts 5 matched excluded T+F | 280 | 1 | — | 0.5447 | — | — | 0.3763 | — | 0.3763 | -3.29 (68.46%) |
| OR | pooled complete starts 5 matched excluded T+F | 280 | 2 | — | 0.6396 | — | — | 0.4511 | — | 0.4511 | -4.28 (61.09%) |
| OR | pooled complete starts 5 matched excluded T+F | 280 | 3 | 1.4141 | 0.8847 | — | 0.6764 | 0.6824 | — | 0.6824 | -7.77 (40.89%) |
| Ttemporalrans | pooled complete starts 5 matched excluded T+F | 280 | 1 | — | 0.7146 | — | — | 0.3762 | 0.3762 | 0.3723 | -2.06 (78.93%) |
| Ttemporalrans | pooled complete starts 5 matched excluded T+F | 280 | 2 | — | 0.8086 | — | — | 0.4620 | 0.4620 | 0.4499 | -3.51 (66.79%) |
| Ttemporalrans | pooled complete starts 5 matched excluded T+F | 280 | 3 | 1.2614 | 1.0788 | 0.7200 | 0.6962 | 0.7256 | 0.7256 | 0.7018 | -7.69 (41.26%) |
| OR | pooled complete starts 5 matched excluded T | 28 | 1 | — | 0.5377 | — | — | 0.3676 | — | 0.3676 | -3.73 (65.07%) |
| OR | pooled complete starts 5 matched excluded T | 28 | 2 | — | 0.6266 | — | — | 0.4358 | — | 0.4358 | -4.60 (58.90%) |
| OR | pooled complete starts 5 matched excluded T | 28 | 3 | 1.4144 | 0.8638 | — | 0.6547 | 0.6607 | — | 0.6607 | -7.95 (40.06%) |
| Ttemporalrans | pooled complete starts 5 matched excluded T | 28 | 1 | — | 0.7157 | — | — | 0.3742 | 0.3742 | 0.3660 | -2.90 (71.60%) |
| Ttemporalrans | pooled complete starts 5 matched excluded T | 28 | 2 | — | 0.8060 | — | — | 0.4554 | 0.4554 | 0.4371 | -4.04 (62.81%) |
| Ttemporalrans | pooled complete starts 5 matched excluded T | 28 | 3 | 1.2604 | 1.0764 | 0.7086 | 0.6750 | 0.7146 | 0.7146 | 0.6809 | -8.00 (39.81%) |
| OR | pooled complete starts 5 matched excluded F | 252 | 1 | — | 0.5455 | — | — | 0.3772 | — | 0.3772 | -3.24 (68.83%) |
| OR | pooled complete starts 5 matched excluded F | 252 | 2 | — | 0.6411 | — | — | 0.4527 | — | 0.4527 | -4.25 (61.34%) |
| OR | pooled complete starts 5 matched excluded F | 252 | 3 | 1.4141 | 0.8870 | — | 0.6789 | 0.6849 | — | 0.6849 | -7.75 (40.98%) |
| Ttemporalrans | pooled complete starts 5 matched excluded F | 252 | 1 | — | 0.7145 | — | — | 0.3764 | 0.3764 | 0.3730 | -1.97 (79.74%) |
| Ttemporalrans | pooled complete starts 5 matched excluded F | 252 | 2 | — | 0.8089 | — | — | 0.4627 | 0.4627 | 0.4513 | -3.45 (67.23%) |
| Ttemporalrans | pooled complete starts 5 matched excluded F | 252 | 3 | 1.2615 | 1.0791 | 0.7213 | 0.6985 | 0.7269 | 0.7269 | 0.7041 | -7.66 (41.42%) |
| OR | start5 complete all | 300 | 1 | — | 0.5495 | — | — | 0.3758 | — | 0.3758 | -3.29 (68.44%) |
| OR | start5 complete all | 300 | 2 | — | 0.6426 | — | — | 0.4493 | — | 0.4493 | -4.26 (61.22%) |
| OR | start5 complete all | 300 | 3 | 1.3970 | 0.8876 | — | 0.6740 | 0.6800 | — | 0.6800 | -7.74 (41.04%) |
| OR | start5 complete trained | 30 | 1 | — | 0.5424 | — | — | 0.3672 | — | 0.3672 | -3.73 (65.06%) |
| OR | start5 complete trained | 30 | 2 | — | 0.6290 | — | — | 0.4341 | — | 0.4341 | -4.58 (59.01%) |
| OR | start5 complete trained | 30 | 3 | 1.3972 | 0.8653 | — | 0.6521 | 0.6581 | — | 0.6581 | -7.91 (40.21%) |
| OR | start5 complete frozen | 270 | 1 | — | 0.5503 | — | — | 0.3768 | — | 0.3768 | -3.25 (68.81%) |
| OR | start5 complete frozen | 270 | 2 | — | 0.6441 | — | — | 0.4510 | — | 0.4510 | -4.23 (61.47%) |
| OR | start5 complete frozen | 270 | 3 | 1.3970 | 0.8900 | — | 0.6765 | 0.6825 | — | 0.6825 | -7.72 (41.13%) |
| OR | start12 complete all | 300 | 1 | — | 0.6178 | — | — | 0.4198 | — | 0.4198 | -3.31 (68.34%) |
| OR | start12 complete all | 300 | 2 | — | 0.7072 | — | — | 0.4965 | — | 0.4965 | -4.28 (61.07%) |
| OR | start12 complete all | 300 | 3 | 1.3097 | 0.9671 | — | 0.7211 | 0.7271 | — | 0.7271 | -7.66 (41.38%) |
| OR | start12 complete trained | 30 | 1 | — | 0.6181 | — | — | 0.3697 | — | 0.3697 | -3.66 (65.61%) |
| OR | start12 complete trained | 30 | 2 | — | 0.6946 | — | — | 0.4378 | — | 0.4378 | -4.50 (59.60%) |
| OR | start12 complete trained | 30 | 3 | 1.3197 | 0.9266 | — | 0.6501 | 0.6561 | — | 0.6561 | -7.78 (40.85%) |
| OR | start12 complete frozen | 270 | 1 | — | 0.6178 | — | — | 0.4254 | — | 0.4254 | -3.27 (68.64%) |
| OR | start12 complete frozen | 270 | 2 | — | 0.7086 | — | — | 0.5030 | — | 0.5030 | -4.26 (61.24%) |
| OR | start12 complete frozen | 270 | 3 | 1.3086 | 0.9716 | — | 0.7290 | 0.7350 | — | 0.7350 | -7.65 (41.44%) |
| OR | start20 partial all | 97 | 1 | — | 0.5343 | — | — | 0.4179 | — | 0.4179 | -3.25 (68.80%) |
| OR | start20 partial all | 97 | 2 | — | 0.6672 | — | — | 0.4910 | — | 0.4910 | -4.25 (61.32%) |
| OR | start20 partial all | 97 | 3 | 1.4246 | 0.9115 | — | 0.7051 | 0.7118 | — | 0.7118 | -7.45 (42.40%) |
| OR | start20 partial trained | 30 | 1 | — | 0.5158 | — | — | 0.3645 | — | 0.3645 | -3.74 (65.01%) |
| OR | start20 partial trained | 30 | 2 | — | 0.6364 | — | — | 0.4296 | — | 0.4296 | -4.53 (59.38%) |
| OR | start20 partial trained | 30 | 3 | 1.4229 | 0.8608 | — | 0.6334 | 0.6393 | — | 0.6393 | -7.59 (41.74%) |
| OR | start20 partial frozen | 67 | 1 | — | 0.5425 | — | — | 0.4418 | — | 0.4418 | -3.04 (70.49%) |
| OR | start20 partial frozen | 67 | 2 | — | 0.6810 | — | — | 0.5185 | — | 0.5185 | -4.13 (62.19%) |
| OR | start20 partial frozen | 67 | 3 | 1.4254 | 0.9341 | — | 0.7372 | 0.7442 | — | 0.7442 | -7.39 (42.70%) |
| Ttemporalrans | start5 complete all | 300 | 1 | — | 0.7301 | — | — | 0.4398 | 0.4398 | 0.4104 | -2.06 (78.93%) |
| Ttemporalrans | start5 complete all | 300 | 2 | — | 0.8240 | — | — | 0.5253 | 0.5253 | 0.4878 | -3.49 (66.92%) |
| Ttemporalrans | start5 complete all | 300 | 3 | 1.2724 | 1.0933 | 0.7818 | 0.7326 | 0.7879 | 0.7879 | 0.7387 | -7.67 (41.34%) |
| Ttemporalrans | start5 complete trained | 30 | 1 | — | 0.7296 | — | — | 0.3752 | 0.3752 | 0.3671 | -2.89 (71.67%) |
| Ttemporalrans | start5 complete trained | 30 | 2 | — | 0.8196 | — | — | 0.4559 | 0.4559 | 0.4380 | -4.02 (62.93%) |
| Ttemporalrans | start5 complete trained | 30 | 3 | 1.2736 | 1.0888 | 0.7080 | 0.6748 | 0.7139 | 0.7139 | 0.6807 | -7.98 (39.89%) |
| Ttemporalrans | start5 complete frozen | 270 | 1 | — | 0.7302 | — | — | 0.4470 | 0.4470 | 0.4152 | -1.97 (79.74%) |
| Ttemporalrans | start5 complete frozen | 270 | 2 | — | 0.8245 | — | — | 0.5330 | 0.5330 | 0.4933 | -3.43 (67.37%) |
| Ttemporalrans | start5 complete frozen | 270 | 3 | 1.2723 | 1.0937 | 0.7900 | 0.7390 | 0.7961 | 0.7961 | 0.7452 | -7.64 (41.50%) |
| Ttemporalrans | start12 partial all | 152 | 1 | — | 0.5854 | — | — | 0.3650 | 0.3650 | 0.3650 | -2.25 (77.17%) |
| Ttemporalrans | start12 partial all | 152 | 2 | — | 0.6894 | — | — | 0.4544 | 0.4544 | 0.4478 | -3.76 (64.83%) |
| Ttemporalrans | start12 partial all | 152 | 3 | 1.2430 | 0.9355 | 0.6796 | 0.6657 | 0.6856 | 0.6856 | 0.6718 | -7.32 (43.05%) |
| Ttemporalrans | start12 partial trained | 30 | 1 | — | 0.5840 | — | — | 0.3630 | 0.3630 | 0.3586 | -2.77 (72.71%) |
| Ttemporalrans | start12 partial trained | 30 | 2 | — | 0.6811 | — | — | 0.4475 | 0.4475 | 0.4339 | -3.98 (63.25%) |
| Ttemporalrans | start12 partial trained | 30 | 3 | 1.2410 | 0.9187 | 0.6672 | 0.6421 | 0.6731 | 0.6731 | 0.6481 | -7.40 (42.64%) |
| Ttemporalrans | start12 partial frozen | 122 | 1 | — | 0.5857 | — | — | 0.3655 | 0.3655 | 0.3666 | -2.13 (78.26%) |
| Ttemporalrans | start12 partial frozen | 122 | 2 | — | 0.6914 | — | — | 0.4561 | 0.4561 | 0.4513 | -3.71 (65.22%) |
| Ttemporalrans | start12 partial frozen | 122 | 3 | 1.2435 | 0.9396 | 0.6826 | 0.6715 | 0.6886 | 0.6886 | 0.6776 | -7.30 (43.15%) |

Observed dead/blown-stage or symbol-error flags: [{'method': 'OR', 'start': 12, 'client_id': 27, 'round_id': 17, 'stage': 1, 'reason': 'coder_stage_rates increment 1.298858253555247'}, {'method': 'OR', 'start': 12, 'client_id': 3, 'round_id': 18, 'stage': 1, 'reason': 'coder_stage_rates increment 4.454071414556109'}, {'method': 'OR', 'start': 12, 'client_id': 21, 'round_id': 19, 'stage': 1, 'reason': 'coder_stage_rates increment 1.6151066185091598'}, {'method': 'OR', 'start': 12, 'client_id': 27, 'round_id': 19, 'stage': 1, 'reason': 'coder_stage_rates increment 1.5293846825001194'}, {'method': 'OR', 'start': 12, 'client_id': 3, 'round_id': 21, 'stage': 1, 'reason': 'coder_stage_rates increment 1.5224518903395405'}, {'method': 'OR', 'start': 12, 'client_id': 27, 'round_id': 17, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 1.298858253555247'}, {'method': 'OR', 'start': 12, 'client_id': 3, 'round_id': 18, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 4.454071414556109'}, {'method': 'OR', 'start': 12, 'client_id': 21, 'round_id': 19, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 1.6151066185091598'}, {'method': 'OR', 'start': 12, 'client_id': 27, 'round_id': 19, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 1.5293846825001194'}, {'method': 'OR', 'start': 12, 'client_id': 3, 'round_id': 21, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 1.5224518903395405'}, {'method': 'OR', 'start': 20, 'client_id': 0, 'round_id': 21, 'stage': 1, 'reason': 'coder_stage_rates increment 2.195603829920507'}, {'method': 'OR', 'start': 20, 'client_id': 0, 'round_id': 22, 'stage': 1, 'reason': 'coder_stage_rates increment 2.67980892251782'}, {'method': 'OR', 'start': 20, 'client_id': 0, 'round_id': 21, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 2.195603829920507'}, {'method': 'OR', 'start': 20, 'client_id': 0, 'round_id': 22, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 2.67980892251782'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 8, 'stage': 1, 'reason': 'coder_stage_rates increment 2.6531180304288045'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 9, 'stage': 1, 'reason': 'coder_stage_rates increment 2.6430114646847036'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 15, 'round_id': 10, 'stage': 1, 'reason': 'coder_stage_rates increment 2.018110041441141'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 10, 'stage': 1, 'reason': 'coder_stage_rates increment 2.631494014921959'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 11, 'stage': 1, 'reason': 'coder_stage_rates increment 3.919884396227316'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 12, 'stage': 1, 'reason': 'coder_stage_rates increment 2.681673407179375'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 13, 'stage': 1, 'reason': 'coder_stage_rates increment 2.533662229572365'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 14, 'stage': 1, 'reason': 'coder_stage_rates increment 1.984160108148696'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 8, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 1.861421784027784'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 9, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 2.207307298874351'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 10, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 2.1687798625640133'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 15, 'round_id': 11, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 1.201050793792182'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 11, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 2.043430115183441'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 12, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 2.150912003800515'}, {'method': 'Ttemporalrans', 'start': 5, 'client_id': 28, 'round_id': 13, 'stage': 1, 'reason': 'oracle_full_si_rans_stage_rates increment 1.8641333714672674'}]. Stage flags use native/full-SI per-stage rANS increments <0.01 or >1.05 bits/float, or nonfinite values. Maximum symbol error rate: 0. Both all-client and symmetrically excluded matched-stage results are reported above.

Mean total rANS overhead is 0.005882 bits/float, already included in rANS columns. Model/setup bytes are separate.

Matched full-SI RD curves (historical artifact: `matched_full_si_rd.png`; omitted from this tree)
