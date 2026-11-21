# Full-vector S training-label diagnostic

The full-vector S model was trained on decoded quantized labels with its encoder frozen during the final S fit. This diagnostic reuses those fitted weights without another fit, then evaluates on the original raw target and transmits all three fitted-model symbol planes. The symbols-only curve excludes acquisition costs deliberately. Stream-paid rates add measured sample prior/coder rates; packet-paid transport uses the complete serialized packet instead of its bare acquisition stream. The packet-paid prior columns retain the stream-paid cross-entropies; packet bytes are not treated as entropy estimates. Model-weight availability retains the source O/S assumption.

Scope: round 5, client 0, fit seed 43; one trained target, no frozen rounds. With/without symmetric client exclusions is identical: no exclusions, 1/1 retained. The source native prior was fitted on the full target; the replay performs no new fit.

## Equal-distortion rate changes (%)

Directed matrices; row versus column, negative favors the row. One-point full-vector final records have no curve gap.

### Full-SI rANS

```text
                     O S full final   S n=3.6M trained S labels: symbols only trained S labels + acquisition, rANS trained S labels + acquisition, packet
          O     +0.000          —     -8.212     -4.262    -61.676    -61.700
S full final          —          —          —          —          —          —
   S n=3.6M     +8.947          —     +0.000     +4.958    -54.962    -54.989
trained S labels: symbols only     +4.452          —     -4.724     +0.000    -59.058    -59.083
trained S labels + acquisition, rANS   +160.935          —   +122.036   +144.246     +0.000     -0.062
trained S labels + acquisition, packet   +161.098          —   +122.168   +144.397     +0.062     +0.000
```

### Native transport

```text
                     O S full final   S n=3.6M trained S labels: symbols only trained S labels + acquisition, rANS trained S labels + acquisition, packet
          O     +0.000          —     -8.212     -4.262    -61.676    -61.700
S full final          —          —          —          —          —          —
   S n=3.6M     +8.947          —     +0.000     +4.958    -54.962    -54.989
trained S labels: symbols only     +4.452          —     -4.724     +0.000    -59.058    -59.083
trained S labels + acquisition, rANS   +160.935          —   +122.036   +144.246     +0.000     -0.062
trained S labels + acquisition, packet   +161.098          —   +122.168   +144.397     +0.062     +0.000
```

## Measurements

Rates are cumulative bits per full-gradient float. All three trained-label views have the same WMAPE at each stage; only acquisition charges differ.

| Method | Stage | Marginal | Joint/pre-fit prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S full final | 3 | 2.374168 | 0.805203 | — | 0.805203 | 0.809880 | — | 0.809880 | -9.511049 (33.453961%) |
| S n=3.6M | 1 | — | 0.502664 | — | 0.501256 | 0.510694 | — | 0.510694 | -5.225069 (54.795710%) |
| S n=3.6M | 2 | — | 0.582264 | — | 0.579282 | 0.588958 | — | 0.588958 | -6.382810 (47.957829%) |
| S n=3.6M | 3 | 1.974444 | 0.765804 | — | 0.761520 | 0.771625 | — | 0.771625 | -9.205960 (34.649901%) |
| trained S labels: symbols only | 1 | — | 0.358079 | — | 0.356701 | 0.361851 | — | 0.361851 | -3.964356 (63.355193%) |
| trained S labels: symbols only | 2 | — | 0.473566 | — | 0.471177 | 0.476608 | — | 0.476608 | -5.296742 (54.345414%) |
| trained S labels: symbols only | 3 | 1.784724 | 0.743157 | — | 0.739771 | 0.745952 | — | 0.745952 | -9.100114 (35.074726%) |
| trained S labels + acquisition, rANS | 1 | — | 1.163283 | — | 1.161904 | 1.171731 | — | 1.171731 | -3.964356 (63.355193%) |
| trained S labels + acquisition, rANS | 2 | — | 1.278769 | — | 1.276380 | 1.286487 | — | 1.286487 | -5.296742 (54.345414%) |
| trained S labels + acquisition, rANS | 3 | 4.158892 | 1.548360 | — | 1.544974 | 1.555832 | — | 1.555832 | -9.100114 (35.074726%) |
| trained S labels + acquisition, packet | 1 | — | 1.163283 | — | 1.161904 | 1.172575 | — | 1.172575 | -3.964356 (63.355193%) |
| trained S labels + acquisition, packet | 2 | — | 1.278769 | — | 1.276380 | 1.287332 | — | 1.287332 | -5.296742 (54.345414%) |
| trained S labels + acquisition, packet | 3 | 4.158892 | 1.548360 | — | 1.544974 | 1.556676 | — | 1.556676 | -9.100114 (35.074726%) |

## Acquisition accounting

| Sample packet bytes | Packet bits/float | Sample prior bits/float | Sample coder bits/float | Sample metadata MiB | Source fit mode |
|---:|---:|---:|---:|---:|---|
| 1133153 | 0.810724 | 0.805203 | 0.809880 | 0.000957 | received_prefix_bins |
