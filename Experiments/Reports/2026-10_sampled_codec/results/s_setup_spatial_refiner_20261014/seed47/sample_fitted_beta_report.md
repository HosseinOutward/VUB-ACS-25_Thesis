# Sample-fitted spatial blend probe

The radius-1 predictor averages decoded sample labels at other positions in the same finite 3×3 kernel. Interior, edge, and corner positions have 8, 5, or 3 possible neighbors. A separate beta per parameter tensor and decoded stage is fitted by L1 on 4,096 received sample labels against the old S decoder output at those sample coordinates. It is validated on a separate 4,096 sample labels per tensor. The raw target is not used in this beta fit or sample validation.
The sample-neighbor context always contains all received labels, but each prediction excludes the label at its own coordinate. No coordinates without a received spatial neighbor are modified. Raw-target scoring follows exact full-vector re-encoding and requires its rANS symbol digest to match the saved payload. The post-decoder blend changes no symbol, prior or payload; sample coordinates remain unchanged.

Artifact provenance:
```json
{
  "sample_manifest_hash": "db41a70e0a84fe709210a6bb73394cd85668596f06b598c2bea2115354a29396",
  "sample_indices_hash": "d28ff4309e3e28fdd46e5768dda95d43f951280b23569defeb0614fe67ee7a94",
  "sample_bins_hash": "71e4eba723ca8c259bf080ff7f56f23c99446f83aed9c37a2217973176be7f1c",
  "saved_s_weights_hash": "e43c7866e1eddc822dbdb909c491f3c89ee4ff5506cd2c11bc60ec2e6e62a55f",
  "beta_artifact_hash": "d5b45920b78f549640f2087c48f9e138f65c2a596f938060e48a3e4fc6ee963b",
  "probe_source_hash": "c38f512065072ee3079f80f06e1f642bec51fd643d8fa74ca850070429cd6c57",
  "sample_context_count": 5060528,
  "sample_context_max_count": 15721315,
  "sample_context_coverage_fraction": 0.32188961292360085,
  "source_vector_hash": "7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3"
}
```

```
[
  {
    "stage": 1,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 53.022581869158984,
    "target_l1": 82.77961261645291,
    "prediction_l1": 80.66565712441422
  },
  {
    "stage": 1,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 125.76243162789318,
    "target_l1": 82.77961261645291,
    "prediction_l1": 59.25736024148062
  },
  {
    "stage": 1,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 52.20241039393657,
    "target_l1": 82.77961261645291,
    "prediction_l1": 76.78625790554668
  },
  {
    "stage": 2,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 48.42348216564889,
    "target_l1": 82.77961261645291,
    "prediction_l1": 78.71959899906415
  },
  {
    "stage": 2,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 125.76243162789318,
    "target_l1": 82.77961261645291,
    "prediction_l1": 59.25736024148062
  },
  {
    "stage": 2,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 47.455947127678826,
    "target_l1": 82.77961261645291,
    "prediction_l1": 75.12370465287773
  },
  {
    "stage": 3,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 6.192681549643394,
    "target_l1": 82.77961261645291,
    "prediction_l1": 81.57958259262944
  },
  {
    "stage": 3,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 125.76243162789318,
    "target_l1": 82.77961261645291,
    "prediction_l1": 59.25736024148062
  },
  {
    "stage": 3,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 6.1927590114730435,
    "target_l1": 82.77961261645291,
    "prediction_l1": 81.57922124716606
  }
]
```

Verified raw-target whole-vector scores:

```
[
  {
    "stage": 1,
    "original_wmape_percent": 54.7126350402832,
    "spatial_blend_wmape_percent": 54.36365509033203,
    "whole_vector_gain_points": 0.3489799499511719,
    "ordinary_original_wmape_percent": 64.56888580322266,
    "ordinary_blend_wmape_percent": 64.05421447753906,
    "sample_original_wmape_percent": 33.95525360107422,
    "sample_blend_wmape_percent": 33.95525360107422,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=fea43716eaaa5b2d regenerated=fea43716eaaa5b2d",
    "full_si_rans_bits_per_float_unchanged": "0.7661815679664936",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5054513460545419,
      0.07806080716946581,
      0.18266941474248594
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11802296340465546,
      0.03979910910129547,
      0.08869938552379608,
      0.00700420094653964
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.2582897932164167",
    "sample_prior_rate_bits_per_float_unchanged": "0.25352565897628665",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 4637825,
    "beta_artifact_hash": "d5b45920b78f549640f2087c48f9e138f65c2a596f938060e48a3e4fc6ee963b"
  },
  {
    "stage": 2,
    "original_wmape_percent": 48.37006378173828,
    "spatial_blend_wmape_percent": 48.08651351928711,
    "whole_vector_gain_points": 0.2835502624511719,
    "ordinary_original_wmape_percent": 55.21466064453125,
    "ordinary_blend_wmape_percent": 54.79647445678711,
    "sample_original_wmape_percent": 33.95525360107422,
    "sample_blend_wmape_percent": 33.95525360107422,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=fea43716eaaa5b2d regenerated=fea43716eaaa5b2d",
    "full_si_rans_bits_per_float_unchanged": "0.7661815679664936",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5054513460545419,
      0.07806080716946581,
      0.18266941474248594
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11802296340465546,
      0.03979910910129547,
      0.08869938552379608,
      0.00700420094653964
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.2582897932164167",
    "sample_prior_rate_bits_per_float_unchanged": "0.25352565897628665",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 4637825,
    "beta_artifact_hash": "d5b45920b78f549640f2087c48f9e138f65c2a596f938060e48a3e4fc6ee963b"
  },
  {
    "stage": 3,
    "original_wmape_percent": 34.998680114746094,
    "spatial_blend_wmape_percent": 34.998355865478516,
    "whole_vector_gain_points": 0.000324249267578125,
    "ordinary_original_wmape_percent": 35.49412536621094,
    "ordinary_blend_wmape_percent": 35.49365234375,
    "sample_original_wmape_percent": 33.95525360107422,
    "sample_blend_wmape_percent": 33.95525360107422,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=fea43716eaaa5b2d regenerated=fea43716eaaa5b2d",
    "full_si_rans_bits_per_float_unchanged": "0.7661815679664936",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5054513460545419,
      0.07806080716946581,
      0.18266941474248594
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11802296340465546,
      0.03979910910129547,
      0.08869938552379608,
      0.00700420094653964
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.2582897932164167",
    "sample_prior_rate_bits_per_float_unchanged": "0.25352565897628665",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 2537611,
    "beta_artifact_hash": "d5b45920b78f549640f2087c48f9e138f65c2a596f938060e48a3e4fc6ee963b"
  }
]
```
