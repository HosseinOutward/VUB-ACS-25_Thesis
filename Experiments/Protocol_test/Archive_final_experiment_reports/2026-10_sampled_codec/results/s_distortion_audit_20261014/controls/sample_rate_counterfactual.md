# O/S sample-rate counterfactual (report-only)

Five-seed normalized-MAE received-prefix S and retained O curves. The two counterfactuals
subtract the measured sample coder stream, with the second also removing the sample metadata
proxy. They hold S's trained model and full-vector distortions fixed, so they are bookkeeping
diagnostics, not deployable S performance or evidence that free raw labels are available.

Rates are averaged per stage and raw WMAPE is averaged before dB conversion. Gap percentages
are recomputed from piecewise-linear equal-distortion curves; component percentages are not
added. The metadata-adjusted column remains an estimate because metadata sizes are standalone
gzip/pickle proxies, not exact additive payload fragments.

| Rate view | Mean rate gap (b/float) | Gap vs O (%) | Shared WMAPE dB |
|---|---:|---:|---:|
| measured_coded_full_si | 0.038128 | +7.017% | -7.345 to -5.241 dB |
| measured_metadata_adjusted_proxy | 0.038849 | +7.140% | -7.345 to -5.241 dB |
| sample_coder_free_counterfactual | -0.223496 | -41.129% | -7.345 to -5.241 dB |
| sample_coder_and_sample_metadata_free_counterfactual | -0.224218 | -41.208% | -7.345 to -5.241 dB |

Mean sample coder cost is 0.261625 b/float; sample prior estimate is 0.257181; sample metadata proxy is 0.000721. Mean sample WMAPE is 33.629% versus 34.805% at the full-vector final stage.
