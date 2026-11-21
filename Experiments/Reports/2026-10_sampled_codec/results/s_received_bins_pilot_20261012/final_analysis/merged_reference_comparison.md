# Received-prefix pilot: full-vector full-SI comparison

Primary rate is cumulative full-vector full-SI rANS, including the complete acquired-sample payload and metadata. “MAE_ref” is retained for context but its stage WMAPE is nonmonotone, so every primary matrix comparison involving it is unrankable. Sample WMAPE is FYI.

References are read-only records from `s_acquisition_loss_residual_anchor_pilot_20261012`; no fit state or sample packet was reused. The pilot and reference manifests match in target, SI, baseline, source, and numerical runtime. Exact acquisition and coordinate/index parity checks are recorded in the completion JSONs.

| Method | WMAPE % by stage | WMAPE dB by stage | Full-SI rANS increment | Full-SI rANS cumulative | SI-prior cumulative | Joint-prior cumulative | Marginal b/float | Sample WMAPE % | Sample prior/rANS b/float | Sample overhead b/float | Metadata MiB |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| O | 71.972638/55.777553/37.495509 | -2.856652/-5.070811/-8.520415 | 0.248873/0.170386/0.286949 | 0.248873/0.419259/0.706208 | 0.243858/0.414024/0.700296 | 0.251859/0.436843/0.733659 | 1.519806 | — | — | — | — |
| MSE_ref | 57.334788/50.380122/36.878039 | -4.831636/-5.954816/-8.664644 | 0.488672/0.094037/0.156840 | 0.488672/0.582709/0.739549 | 0.479023/0.572923/0.729478 | 0.484449/0.609723/0.782971 | 1.848392 | 35.1152 | 0.253369/0.258044 | 0.005882 | 0.000961 |
| MAE_ref | 55.252055/58.053657/34.230888 | -5.153031/-4.723408/-9.311637 | 0.498022/0.124040/0.172025 | 0.498022/0.622062/0.794087 | 0.488648/0.612527/0.784244 | 0.490729/0.696215/0.904942 | 1.852618 | 33.4692 | 0.259032/0.263488 | 0.005882 | 0.000961 |
| MSE_received | 56.205928/49.467263/36.048549 | -5.004358/-6.113642/-8.862244 | 0.505250/0.078264/0.182667 | 0.505250/0.583514/0.766180 | 0.495593/0.573620/0.755858 | 0.497001/0.576601/0.760141 | 1.973142 | 35.1152 | 0.253369/0.258044 | 0.005882 | 0.000960 |
| MAE_received | 54.795710/47.957829/34.649901 | -5.225069/-6.382810/-9.205960 | 0.510694/0.078264/0.182667 | 0.510694/0.588958/0.771625 | 0.501256/0.579282/0.761520 | 0.502664/0.582264/0.765804 | 1.974444 | 33.4692 | 0.259032/0.263488 | 0.005882 | 0.000960 |
| MSE_reencode_frozen | 55.996990/49.579231/35.925694 | -5.036706/-6.094004/-8.891897 | 0.505441/0.078450/0.182781 | 0.505441/0.583891/0.766672 | 0.495756/0.573988/0.756302 | 0.498555/0.596851/0.786710 | 1.973142 | 35.1152 | 0.253369/0.258044 | 0.005882 | 0.000960 |

Full directed equal-distortion gap matrix, row versus column (negative favors row; nonmonotone primary curves remain `—`):

```text
                     O    MSE_ref    MAE_ref MSE_received MAE_received MSE_reencode_frozen
          O     +0.000    -10.838          —    -10.535     -8.212    -10.503
    MSE_ref    +12.155     +0.000          —     -0.047     +2.121     -0.063
    MAE_ref          —          —          —          —          —          —
MSE_received    +11.775     +0.047          —     +0.000     +2.169     -0.006
MAE_received     +8.947     -2.077          —     -2.123     +0.000     -2.142
MSE_reencode_frozen    +11.735     +0.063          —     +0.006     +2.189     +0.000
```

Pairwise shared WMAPE-dB spans:

- O/MSE_ref: [-8.520415, -4.831636] dB
- O/MAE_ref: [-8.520415, -4.723408] dB
- O/MSE_received: [-8.520415, -5.004358] dB
- O/MAE_received: [-8.520415, -5.225069] dB
- O/MSE_reencode_frozen: [-8.520415, -5.036706] dB
- MSE_ref/MAE_ref: [-8.664644, -4.831636] dB
- MSE_ref/MSE_received: [-8.664644, -5.004358] dB
- MSE_ref/MAE_received: [-8.664644, -5.225069] dB
- MSE_ref/MSE_reencode_frozen: [-8.664644, -5.036706] dB
- MAE_ref/MSE_received: [-8.862244, -5.004358] dB
- MAE_ref/MAE_received: [-9.205960, -5.225069] dB
- MAE_ref/MSE_reencode_frozen: [-8.891897, -5.036706] dB
- MSE_received/MAE_received: [-8.862244, -5.225069] dB
- MSE_received/MSE_reencode_frozen: [-8.862244, -5.036706] dB
- MAE_received/MSE_reencode_frozen: [-8.891897, -5.225069] dB

All valid monotone curves share [-8.520415, -5.225069] dB. On that identical interval, the fresh O, prior current-e1 MSE, new received-bin MSE, new received-bin MAE, and frozen re-encode MSE gaps versus O are +0.000%, +11.350%, +11.301%, +8.947%, and +11.350%, respectively. The new received-bin MAE is -2.159% versus current-e1 MSE on that same interval. MAE_ref is excluded because its WMAPE increases at stage 2.

The new MSE received-bin and frozen re-encode MSE acquisition hashes both equal the prior current-e1 MSE hash; their coordinate/index hashes and sample costs match exactly. New MAE received-bin acquisition and sample hashes/costs match the prior current-e1 MAE reference. Thus the final-fit mode is the controlled difference. The frozen re-encode control uses bins regenerated from decoded teacher values and may not match deployment bins; evaluation uses unchanged deployed symbols and charges the same acquired payload.
