# Completed full-vector S study, 16 October 2026

Both detached runs completed successfully: 3/3 original cases and 1/1 retained-model replay. All measured symbol error rates are zero; the replay preserved its fitted weights and reproduced the original joint-prior cross-entropy.

Scope: SVHN/ResNet18, trace and fit seed 43, target round 5/client 0, baseline client 1, 11,181,642 floats, 150 causal decoder-visible SI columns from preceding history. This is a single-gradient, one-trained-round pilot with no frozen rounds. With and without symmetric whole-window client exclusions is identical: no exclusions, 1/1 target retained. These measurements do not establish a population effect or optimizer-seed uncertainty.

Full-SI rANS is primary. Native transport was measured separately and is equal here. Model-weight transmission retains the existing O/S assumption. Acquisition uses its frozen baseline/refiner prior; final new-model priors were actually fine-tuned upstream on current target symbols. The replay performs no further quantizer or prior fitting. Prior/quantizer stages remain distinct from actual rANS coding.

Fit-free excludes acquisition deliberately and measures the fitted model trained on received quantized full-vector labels. Fit+rANS adds the measured full acquisition stream once; Fit+packet adds the complete serialized acquisition packet instead of its bare stream. All three use identical weights, symbols and distortion. The encoder stayed frozen during this S fit, whereas O uses its own fitting recipe; the residual free-acquisition gap is not a clean estimate of label corruption alone.

Acq-full is a progressive curve through the acquisition stages, not progressive delivery of the newly fitted S model. Standard S-full requires its complete acquisition before fitting and replaces every output coordinate with that received reconstruction, so its actual trained-round result is one point. Integrated curve gaps for S-full are unavailable; no extrapolation is performed.

## Naming used in this report

The labels below map onto three S variants. Code names are unchanged.

| Label | Variant | Code |
|---|---|---|
| O | Oracle: full current target free at the fitter. | `O`/`OR` |
| S-3.6M | S with sampling and compressed acquisition: 3.6M coordinates acquired through the preceding model's 3+1 planes, decoder-only fit, received values replace sampled positions. | `S`/`SR` |
| Acq-full | S without sampling, transmission RD: the progressive acquisition stream over all coordinates. | `S`/`SR`, `sample_size` = vector size |
| S-full | Final point of Acq-full. Full coverage replaces every coordinate, so the new model sends nothing; this row duplicates Acq-full stage 4. | same run |
| Fit-free / Fit+rANS / Fit+packet | S without sampling, post-training RD: the model fitted on the full received labels, run on the raw target with every symbol sent and replacement disabled. Fit-free excludes acquisition; the other two charge its stream or full packet once, so they pay for every coordinate twice. | `full_vector_label_diagnostic.py` |
| S-raw s43 / S-raw avg20 | S with raw sampling, acquisition free: S08 fit on 3.6M exact raw labels, every symbol sent, no replacement. Seed 43 is fit-seed matched; avg20 averages fit seeds 43–62. Taken from the earlier [S04/S08 study](S04_S08_EXPANDED_SEED_REPORT.md), not refitted here. | historical `S` with `raw_sample_oracle`, now `SO`/`SOR` |

S-raw records predate raw-packet accounting and charge zero sample cost. They share this study's target, trace, preceding model and initial weights (state hash `082ab357…`); their F curve equals Acq-full stages 1–3 exactly. O is this study's fresh seed-43 O.

## Main measurements

| View | Final stream/adjusted bits per float | Final WMAPE dB (raw %) | Equal-distortion rate change versus O |
|---|---:|---:|---:|
| O | 0.706208 | -8.520415 (37.495509%) | +0.000% |
| S-raw s43 | 0.729690 | -9.009340 (35.443189%) | +2.093% |
| S-raw avg20 | 0.709584 | -8.612705 (37.099217%) | +5.828% |
| S-3.6M | 0.771625 | -9.205960 (34.649901%) | +8.947% |
| S-full | 0.809880 | -9.511049 (33.453961%) | — |
| Acq-full | 0.809880 | -9.511049 (33.453961%) | +18.290% |
| Fit-free | 0.745952 | -9.100114 (35.074726%) | +4.452% |
| Fit+rANS | 1.555832 | -9.100114 (35.074726%) | +160.935% |
| Fit+packet | 1.556676 | -9.100114 (35.074726%) | +161.098% |

Full acquisition packet: 1,133,153 bytes, 0.810724 bits/float. Bare acquisition rANS: 0.809880 bits/float. Packet wrapping adds 0.000844 bits/float (0.104% of packet rate).

The final acquired reconstruction has 33.453961% WMAPE. Replacing direct acquisition values with the fitted three-stage model gives 35.074726% WMAPE at its final stage, while requiring the extra symbol stream. Endpoints have different distortions and are not the equal-distortion metric.

## Added: S with raw sampling (S-raw)

Gaps recomputed with `rd_metrics.rd_curve_gap` from the source records; the existing pairs reproduce the matrix above exactly. Historical S-raw records store per-stage increments, cumulated here. Native and full-SI rANS are identical for all 20 S-raw seeds, so one matrix is shown. All S-raw symbol errors are zero.

Full-SI rANS, row versus column (%), negative favors the row:

```text
                     O  S-raw s43 S-raw avg20   S-3.6M  Acq-full  Fit-free  Fit+rANS
          O     +0.000     -2.050     -5.507    -8.212   -15.462    -4.262   -61.676
  S-raw s43     +2.093     +0.000     -3.269    -6.948   -12.012    -2.284   -60.130
S-raw avg20     +5.828     +3.380     +0.000    -4.822    -9.707    +0.856   -59.479
     S-3.6M     +8.947     +7.467     +5.066    +0.000    -3.734    +4.958   -54.962
   Acq-full    +18.290    +13.652    +10.751    +3.879    +0.000   +10.693   -54.680
   Fit-free     +4.452     +2.337     -0.849    -4.724    -9.660    +0.000   -59.058
   Fit+rANS   +160.935   +150.817   +146.785  +122.036  +120.652  +144.246    +0.000
```

| View | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S-raw s43 | 1 | — | 0.341731 | — | 0.338706 | 0.344015 | — | 0.344015 | -3.764940 (64.826565%) |
| S-raw s43 | 2 | — | 0.465505 | — | 0.451277 | 0.456722 | — | 0.456722 | -5.264335 (54.548552%) |
| S-raw s43 | 3 | 1.724025 | 0.744573 | — | 0.723721 | 0.729690 | — | 0.729690 | -9.009340 (35.443189%) |
| S-raw avg20 | 1 | — | 0.351576 | — | 0.340743 | 0.345994 | — | 0.345994 | -3.551219 (66.441442%) |
| S-raw avg20 | 2 | — | 0.552514 | — | 0.448929 | 0.454378 | — | 0.454378 | -4.904066 (56.858673%) |
| S-raw avg20 | 3 | 1.665389 | 0.818854 | — | 0.703588 | 0.709584 | — | 0.709584 | -8.612705 (37.099217%) |

Seed 43 is a favourable S-raw draw: S-raw s43 beats S-raw avg20 by 3.27%. The fresh O has one fit seed, so seed-matched O vs S-raw s43 (+2.09%) is the paired comparison, and avg20 (+5.83%) mixes O's single seed with S-raw's seed mean.

## Full square directed rate changes (%)

Row versus column; negative favors the row. Reverse percentages are recomputed. Rates and raw WMAPE are averaged before dB conversion and rd_curve_gap (one observation in this pilot). Each pair uses its shared monotone distortion range. With/without exclusions share these same matrices and 1/1 coverage.

Full-SI rANS (primary):

```text
                     O     S-3.6M     S-full   Acq-full   Fit-free   Fit+rANS Fit+packet
          O     +0.000     -8.212          —    -15.462     -4.262    -61.676    -61.700
     S-3.6M     +8.947     +0.000          —     -3.734     +4.958    -54.962    -54.989
     S-full          —          —          —          —          —          —          —
   Acq-full    +18.290     +3.879          —     +0.000    +10.693    -54.680    -54.708
   Fit-free     +4.452     -4.724          —     -9.660     +0.000    -59.058    -59.083
   Fit+rANS   +160.935   +122.036          —   +120.652   +144.246     +0.000     -0.062
 Fit+packet   +161.098   +122.168          —   +120.788   +144.397     +0.062     +0.000
```

Native transport (separately computed):

```text
                     O     S-3.6M     S-full   Acq-full   Fit-free   Fit+rANS Fit+packet
          O     +0.000     -8.212          —    -15.462     -4.262    -61.676    -61.700
     S-3.6M     +8.947     +0.000          —     -3.734     +4.958    -54.962    -54.989
     S-full          —          —          —          —          —          —          —
   Acq-full    +18.290     +3.879          —     +0.000    +10.693    -54.680    -54.708
   Fit-free     +4.452     -4.724          —     -9.660     +0.000    -59.058    -59.083
   Fit+rANS   +160.935   +122.036          —   +120.652   +144.246     +0.000     -0.062
 Fit+packet   +161.098   +122.168          —   +120.788   +144.397     +0.062     +0.000
```

## Stage RD tables

Cumulative bits/full-vector float. Marginal is scalar and appears only at the final stage. Temporal measurements are unavailable. Joint/frozen means the preserved joint prior for fitted models and the frozen acquisition prior for Acq-full/S-full. Full-SI prior combines frozen acquisition CE with any separately fine-tuned ordinary-stream CE; S-full has no ordinary stream. Packet-paid prior/marginal columns retain entropy estimates from the stream-paid view; serialized packet bytes only adjust transport. Acquisition marginal breakdown is not reported.

| View | Stage | Marginal | Joint/frozen prior | Temporal prior | Full-SI prior | Native | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S-3.6M | 1 | — | 0.502664 | — | 0.501256 | 0.510694 | — | 0.510694 | -5.225069 (54.795710%) |
| S-3.6M | 2 | — | 0.582264 | — | 0.579282 | 0.588958 | — | 0.588958 | -6.382810 (47.957829%) |
| S-3.6M | 3 | 1.974444 | 0.765804 | — | 0.761520 | 0.771625 | — | 0.771625 | -9.205960 (34.649901%) |
| S-full | 3 | 2.374168 | 0.805203 | — | 0.805203 | 0.809880 | — | 0.809880 | -9.511049 (33.453961%) |
| Acq-full | 1 | — | 0.366520 | — | — | 0.372292 | — | 0.372292 | -3.093789 (70.034263%) |
| Acq-full | 2 | — | 0.490296 | — | — | 0.496130 | — | 0.496130 | -4.631368 (58.672093%) |
| Acq-full | 3 | — | 0.765840 | — | — | 0.771315 | — | 0.771315 | -8.779111 (36.395230%) |
| Acq-full | 4 | — | 0.805203 | — | — | 0.809880 | — | 0.809880 | -9.511049 (33.453961%) |
| Fit-free | 1 | — | 0.358079 | — | 0.356701 | 0.361851 | — | 0.361851 | -3.964356 (63.355193%) |
| Fit-free | 2 | — | 0.473566 | — | 0.471177 | 0.476608 | — | 0.476608 | -5.296742 (54.345414%) |
| Fit-free | 3 | 1.784724 | 0.743157 | — | 0.739771 | 0.745952 | — | 0.745952 | -9.100114 (35.074726%) |
| Fit+rANS | 1 | — | 1.163283 | — | 1.161904 | 1.171731 | — | 1.171731 | -3.964356 (63.355193%) |
| Fit+rANS | 2 | — | 1.278769 | — | 1.276380 | 1.286487 | — | 1.286487 | -5.296742 (54.345414%) |
| Fit+rANS | 3 | 4.158892 | 1.548360 | — | 1.544974 | 1.555832 | — | 1.555832 | -9.100114 (35.074726%) |
| Fit+packet | 1 | — | 1.163283 | — | 1.161904 | 1.172575 | — | 1.172575 | -3.964356 (63.355193%) |
| Fit+packet | 2 | — | 1.278769 | — | 1.276380 | 1.287332 | — | 1.287332 | -5.296742 (54.345414%) |
| Fit+packet | 3 | 4.158892 | 1.548360 | — | 1.544974 | 1.556676 | — | 1.556676 | -9.100114 (35.074726%) |

Flags: no symbol errors. Repeated S-full stages and its zero later ordinary-stream increments are the expected full-coverage replacement behavior, not evidence of dead learned heads. Other displayed curves have strictly increasing transport rates and decreasing WMAPE; no monotonicity repair was applied.

## Retained source reports

- [Full-vector acquisition report](../results/s_full_vector_20261016/final_analysis/full_vector_rd.md)
- [Training-label diagnostic](../results/s_full_vector_labels_20261016/diagnostic.md)
- [Acquisition plot](../results/s_full_vector_20261016/final_analysis/full_vector_rd.png)
- [Training-label plot](../results/s_full_vector_labels_20261016/diagnostic.png)
