**Completed: three new O fits; twelve matched fits including retained controls.**
The new worker and live plotter both exited with code **0**. All new native streams have
zero symbol errors; all stages decrease distortion. No stream-growth or full-target
joint-prior/marginal failures were flagged. No clients were excluded (one target retained).
The original O/S/T records are reused without further fitting, and the new O control
shares their exact starting prefix, target, full SI and numerical policy.

On this fixed gradient, S retains its advantage after matching the optimizer settings:
S versus `O_tau025` is **−4.024879%** on the median full-SI rANS curves, with paired gaps
**−3.676251%, −5.188801%, −3.474724%** (three wins out of three), median **−3.676251%**.
The original S/O median-curve gap was **−2.567006%**. Applying tau 0.25 to full-target O
therefore does not account for that observed S advantage; the matched-settings result
supports a sampling-related effect in this single-gradient diagnostic.

`O_tau025` versus original O has a median-curve gap of **+1.953427%**, but its individual
paired gaps are **+7.670517%, −4.659207%, −1.564142%**, median **−1.564142%** (two wins
out of three). The difference between those summaries is retained rather than averaging
gap percentages or treating the median curve as a single trained machine. It does not
establish that tau 0.5 is generally optimal for O, or that sampling wins across clients.

All percentages above are directed equal-distortion rate changes; negative favors the
named row. Using the historical symmetric convention instead gives S/`O_tau025`
**-4.109274%** on median curves and **-3.746404%** as the paired-seed median.

Expanded raw tables, all five-method matrices, per-seed comparisons and PNG/PDF curves:
`_/experiments/matched_o_tau025_svhn_seed43base_20261008_analysis`.
The new worker runs serially; earlier control timings include concurrent GPU use, so the
mixed timing columns are not a matched throughput benchmark. The prior-fit checks confirm
that encoder/decoder weights stay fixed during the subsequent entropy-prior fitting.
