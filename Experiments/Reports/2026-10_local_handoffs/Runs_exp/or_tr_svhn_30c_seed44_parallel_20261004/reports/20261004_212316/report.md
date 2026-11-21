# Seed-44 OR/Ttemporalrans progress report — 2026-10-04T21:23:16+02:00

Both methods are running concurrently as detached services with live plotters. No detected runner errors in the latest scheduled health records. OR/start5 was preserved intact through the memory-cleanup handoff.

| Method | Start | Recorded / scheduled | Phase coverage | Completed? |
|---|---:|---:|---|---|
| OR | 5 | 300/300 | frozen: 270, trained: 30 | Yes |
| OR | 12 | 4/300 | trained: 4 | No |
| OR | 20 | 0/300 | — | No |
| Ttemporalrans | 5 | 10/300 | trained: 10 | No |
| Ttemporalrans | 12 | 0/300 | — | No |
| Ttemporalrans | 20 | 0/300 | — | No |

Unique continuation coverage: 314/1,800 client-rounds. The original serial copy of OR/start5 is not counted again.
SVHN/ResNet-18; FL and replay seed 44; all 30 clients; starts 5/12/20; one trained + nine frozen rounds. Three binary planes, rANS 2048 lanes, eight maximum training attempts per lineage. Five-slot warm pool: clients 0–4 cold, clients 5–29 warm from two parents.
Trace generation stays on cuda:0 (RTX 3090 in the recorded torch device order); OR fits on torch GPU 1 (TITAN RTX), Ttemporalrans on torch GPU 0 (RTX 3090). Memory cleanup drops unused references and bookkeeping without changing coded values or learned weights.
Initial history is raw; subsequent SI uses decoder-visible reconstructions in normal client order. OR has full/server SI. Ttemporalrans quantization/native coding uses worker temporal SI; its separately fitted full-SI prior/coder comparison is server-side. Prior weights and shared warm-pool knowledge are study/oracle assumptions rather than fully charged transmitted information.
Frozen rounds evaluate fixed trained/fine-tuned prior weights on refreshed target symbols and SI. They do not refit quantizers or priors.

The primary comparison is the complete one-trained-plus-nine-frozen window, using means of cumulative rates and raw WMAPE before converting WMAPE to dB and applying rd_curve_gap. No complete paired window exists yet; starts 12/20 and pooled-start comparisons are unavailable.

## Complete protocol comparison: full-SI rANS

All clients:

| Row / column | OR | Ttemporalrans |
|---|---:|---:|
| OR | — | — |
| Ttemporalrans | — | — |

With symmetric whole-window exclusions:

| Row / column | OR | Ttemporalrans |
|---|---:|---:|
| OR | — | — |
| Ttemporalrans | — | — |

## Partial matched trained-only diagnostic

Start5, round5 only, clients [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]: 10/300 planned matched client-rounds, 10/30 clients. Includes the first five cold clients and only the available warm clients. This is not a complete protocol result.
Observed whole-window union of flagged clients: none. Retained matched observations: 10/10; retained matched clients: 10/10. Ttemporalrans future rounds are still unobserved.
Every percentage below is rd_curve_gap(row, column), computed independently in both directions; negative favors the row. Full-SI rANS is primary. Native transport is separate (OR full SI versus Ttemporalrans temporal SI).

### Full-SI rANS — All matched clients

| Row / column | OR | Ttemporalrans |
|---|---:|---:|
| OR | — | -4.78% |
| Ttemporalrans | +5.02% | — |

### Full-SI rANS — Symmetric exclusions

| Row / column | OR | Ttemporalrans |
|---|---:|---:|
| OR | — | -4.78% |
| Ttemporalrans | +5.02% | — |

### Native rANS — All matched clients

| Row / column | OR | Ttemporalrans |
|---|---:|---:|
| OR | — | -9.15% |
| Ttemporalrans | +10.07% | — |

### Native rANS — Symmetric exclusions

| Row / column | OR | Ttemporalrans |
|---|---:|---:|
| OR | — | -9.15% |
| Ttemporalrans | +10.07% | — |

## Stage RD measurements

All rates are cumulative bits/float. Missing measurements are —. Marginal and fine-tuned prior fields are scalar totals, shown only at the final stage. Joint prior is the preserved pre-finetuning prior; its frozen rates are reevaluated on the current symbols/SI.

| Method | Start/window | Phase | Stage | Marginal | Joint prior, pre-fit | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| OR | start5 | Complete overall: trained+9 frozen (300) | 1 | — | 0.5495 | — | — | 0.3758 | — | 0.3758 | -3.29 (68.44%) |
| OR | start5 | Complete overall: trained+9 frozen (300) | 2 | — | 0.6426 | — | — | 0.4493 | — | 0.4493 | -4.26 (61.22%) |
| OR | start5 | Complete overall: trained+9 frozen (300) | 3 | 1.3970 | 0.8876 | — | 0.6740 | 0.6800 | — | 0.6800 | -7.74 (41.04%) |
| OR | start5 | Trained only (30) | 1 | — | 0.5424 | — | — | 0.3672 | — | 0.3672 | -3.73 (65.06%) |
| OR | start5 | Trained only (30) | 2 | — | 0.6290 | — | — | 0.4341 | — | 0.4341 | -4.58 (59.01%) |
| OR | start5 | Trained only (30) | 3 | 1.3972 | 0.8653 | — | 0.6521 | 0.6581 | — | 0.6581 | -7.91 (40.21%) |
| OR | start5 | Frozen only (270) | 1 | — | 0.5503 | — | — | 0.3768 | — | 0.3768 | -3.25 (68.81%) |
| OR | start5 | Frozen only (270) | 2 | — | 0.6441 | — | — | 0.4510 | — | 0.4510 | -4.23 (61.47%) |
| OR | start5 | Frozen only (270) | 3 | 1.3970 | 0.8900 | — | 0.6765 | 0.6825 | — | 0.6825 | -7.72 (41.13%) |
| OR | start5 | Partial matched trained only | 1 | — | 0.5786 | — | — | 0.3700 | — | 0.3700 | -3.71 (65.23%) |
| OR | start5 | Partial matched trained only | 2 | — | 0.6896 | — | — | 0.4399 | — | 0.4399 | -4.58 (59.01%) |
| OR | start5 | Partial matched trained only | 3 | 1.3862 | 0.9338 | — | 0.6691 | 0.6752 | — | 0.6752 | -8.09 (39.38%) |
| Ttemporalrans | start5 | Partial matched trained only | 1 | — | 0.7401 | — | — | 0.3778 | 0.3778 | 0.3692 | -2.98 (70.99%) |
| Ttemporalrans | start5 | Partial matched trained only | 2 | — | 0.8335 | — | — | 0.4634 | 0.4634 | 0.4437 | -4.14 (62.12%) |
| Ttemporalrans | start5 | Partial matched trained only | 3 | 1.2956 | 1.1127 | 0.7237 | 0.6879 | 0.7297 | 0.7297 | 0.6939 | -8.15 (39.11%) |
| OR | start12 | Partial trained only | 1 | — | 0.7371 | — | — | 0.3736 | — | 0.3736 | -3.95 (63.49%) |
| OR | start12 | Partial trained only | 2 | — | 0.8191 | — | — | 0.4493 | — | 0.4493 | -4.84 (57.29%) |
| OR | start12 | Partial trained only | 3 | 1.5461 | 1.0572 | — | 0.6756 | 0.6817 | — | 0.6817 | -8.40 (38.04%) |

Ttemporalrans frozen-only measurements are unavailable. No stages are flagged in any available case under the native/full-SI per-stage rANS <0.01 or >1.05 bits/float rule. With no observed flags, the all-client and exclusion tables/matrices are identical; future Ttemporalrans failures remain unknown.
Maximum symbol error rate in all available observations: 0. Mean total rANS overhead: 0.005882 bits/float; already included in reported native/temporal/full-SI rANS rates. Serialized payload-plus-model sizes are not mixed into these curves.

Partial trained-only full-SI comparison (historical artifact: `matched_full_si_rd.png`; omitted from this tree)
