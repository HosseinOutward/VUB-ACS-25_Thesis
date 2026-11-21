# Archived side-information prediction study: SVHN / ResNet18

Audited 18 November 2026. No new prediction experiment was run. The briefly launched quantizer pilot was stopped through its specific systemd unit, `fl-wz-history-value-svhn-pilot-20261118`; it produced no compression measurements. Its scaffolding was moved out of the repository source tree. The working tree is clean.

## The archive the question refers to

The relevant retained results are `Experiments/statistical_relation_boosting/results/predictability_gpu0.csv`, setup `r18_svhn`. These are continuous-value regression results independent of LWZQ training, despite the current README/script describing a later sign-classification experiment. The model labels `hgb_k*` actually correspond to LightGBM regression in the recovered source.

The old README links a missing `Experiments/review_before_simplification/statistical_relation_boosting/` directory. Its source and report survive in `../FL_WZ_Quant_archive_2026-09-15/FL_WZ_Quant_refactor_sources_20260914_151232.tar.gz`. Exact copies of its README, report, `experiment/run.py`, and `experiment/analyse.py` were extracted to `source/` beside this audit. They were inspected, not executed or modified.

## Actual retained design

- 30 clients supply side information; only clients 5, 17 and 29 are prediction targets.
- Four SVHN target rounds: 12, 29, 45 and 59. This gives 12 matched client-round prediction problems, each evaluated at k=1,5,10,30, plus zero/persistence baselines: 72 retained rows, with no duplicate case/model keys.
- Six strictly preceding updates per included client. In addition, every included client with smaller id contributes its CURRENT update. Hence k=30 has 185, 197 or 209 columns; k=1 has six columns. This is documented behavior, not an accidental future-target leak, but it does not isolate the value of past histories alone.
- Target clients are always retained in nested, seeded client subsets.
- 800,000 sampled coordinates in the training pool and 600,000 separate held-out coordinates per problem. A random coordinate permutation defines disjoint train/test sets. The regressor fits to current-target training coordinates: this is an oracle spatial-generalization experiment, not a model trained only on older rounds and forecasting a wholly unseen round.
- The online path uses LightGBM squared-loss regression, up to 1,000 trees, learning rate 0.03, 63 leaves, a minimum summed leaf weight of 50 and validation early stopping after 40 iterations. The training pool is deduplicated approximately at 26 float-prefix bits with group means/count weights, then split 90/10 for fit/early stopping. Test coordinates remain uncollapsed.
- All history and labels are normalized with the CURRENT target's per-parameter-tensor scale/center. These are privileged target-derived metadata, granted equally to both predictors. MSE is measured in these normalized units, not original gradient units. Normalization-layer parameters and unusable zero-scale slices are excluded. There is no measured bitrate for this metadata or predictor weights.
- These are uncompressed FL updates, not lossy decoder reconstructions. The recovered runner defaults to one seed (43), 30 IID clients, 60 rounds and five local epochs, with momentum at the server. The CSV contains no full immutable run manifest, so exact source-to-run provenance cannot be established from the aggregate CSV alone.

## Recomputed evidence

For the 12 matched target-client/round problems, average MSE is 3.025592 with own history and 2.541606 with all-client SI: a 15.996% reduction. All 12 comparisons favor all-client SI; individual reductions range from 12.62% to 19.95%. Reductions after averaging MSE over the three target clients are 16.38%, 16.23%, 16.24%, and 15.10% at rounds 12, 29, 45, and 59, respectively.

At k=5 and k=10, pooled normalized MSE is 2.886199 and 2.766520. The full summary and the 72 selected original records are retained as `svhn_summary.csv` and `svhn_regression_retained_rows.csv` beside this audit.

The recorded `bits_gain` is exactly `0.5 * log2(var_y / mse)` (verified numerically from every retained SVHN row). It is a Gaussian variance/MSE proxy, not conditional entropy, an actual coder measurement, or an equal-distortion RD-curve result. Applying that proxy after pooling MSE gives 0.12574 additional bits/element for all-client versus own-history prediction. Averaging individual bit gains gives a different statistic and is not used for this pooled number.

`results/history/pre_purge_gpu1.csv` and `results/history/pre_nodecay_20260809_1151/predictability_gpu1.csv` contain an older SVHN trajectory at rounds 16,30,45,59. Their SVHN rows agree to floating-point serialization precision; they are not two independent replications. The recovered prose report describes an even earlier 22-round / five-target / low-learning-rate study. Its 9–12% headline is a relative increase in a bit-gain proxy, not a measured bitrate saving and not the current retained CSV design. Do not merge these versions.

## Validity and interpretation

The retained records provide useful, consistent evidence that extra decoder information helps a non-NN predictor in this particular 30-client SVHN trajectory. Held-out coordinates and validation-based fitting make this substantially more relevant to the information question than O versus T quantizer comparisons.

They do not settle how much ALL CLIENTS' PAST HISTORIES alone help: the strongest condition also receives other clients' current values. Client 0, which would have no earlier-current-client information, was deliberately not evaluated. Nor do they establish a fundamental information limit: one finite tree predictor can miss nonlinear conditional-mean or conditional-scale information. Prediction MSE alone cannot determine compression gain without a source/residual distribution and distortion/coding assumptions.

The apparent large sample size is within one trajectory. There are three target clients, four chosen rounds, one split/seed and no saved uncertainty estimates or blocked/forward-held-out replication. Current-target normalization further limits a strict history-only reading. Raw sampled histories, fitted models and original current-run metadata are not present in the working tree, so the aggregate arithmetic is reproducible but the fits are not currently independently reproducible from retained working-tree artifacts.

The recovered offline `analyse.py` main path also references an undefined `split_at` when scoring; the online `run.py -> window_rows` path uses `X[keep_test]` correctly. This is a reproduction issue in the offline script, not evidence that the retained online results used the wrong test rows.

**Verdict:** credible exploratory evidence of about 16% lower normalized prediction MSE from additional all-client decoder SI; insufficient evidence for a numerical past-history-only compression benefit or an information-theoretic limit. No additional experiment is running.
