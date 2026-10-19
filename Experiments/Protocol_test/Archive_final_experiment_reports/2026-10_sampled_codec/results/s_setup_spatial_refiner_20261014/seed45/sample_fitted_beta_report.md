# Sample-fitted spatial blend probe

The radius-1 predictor averages decoded sample labels at other positions in the same finite 3×3 kernel. Interior, edge, and corner positions have 8, 5, or 3 possible neighbors. A separate beta per parameter tensor and decoded stage is fitted by L1 on 4,096 received sample labels against the old S decoder output at those sample coordinates. It is validated on a separate 4,096 sample labels per tensor. The raw target is not used in this beta fit or sample validation.
The sample-neighbor context always contains all received labels, but each prediction excludes the label at its own coordinate. No coordinates without a received spatial neighbor are modified. Raw-target scoring follows exact full-vector re-encoding and requires its rANS symbol digest to match the saved payload. The post-decoder blend changes no symbol, prior or payload; sample coordinates remain unchanged.

Artifact provenance:
```json
{
  "sample_manifest_hash": "715473e525919321dee383c459963930a4afcabee298dd12b1b5813be9e9f0f1",
  "sample_indices_hash": "625c9c1b3e12764802da24f9392d00535f62f47b8800af58be350bf0b782d739",
  "sample_bins_hash": "58653e041392f872085527cb1d1bf7606cf21aac2f04d284207598e7dcde00c1",
  "saved_s_weights_hash": "7737af06dcf84ac7b6b2ecf06470e7b5630fed6466cd1b507fc18f411187b62e",
  "beta_artifact_hash": "286b50c30339ba56089229cf24a625c12221fb3fde212b055f9d4ac096340ba4",
  "probe_source_hash": "c38f512065072ee3079f80f06e1f642bec51fd643d8fa74ca850070429cd6c57",
  "sample_context_count": 5063590,
  "sample_context_max_count": 15720159,
  "sample_context_coverage_fraction": 0.3221080651919615,
  "source_vector_hash": "7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3"
}
```

```
[
  {
    "stage": 1,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 53.15994770948923,
    "target_l1": 82.56897704412154,
    "prediction_l1": 76.25686969185045
  },
  {
    "stage": 1,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.80286067314,
    "target_l1": 82.56897704412154,
    "prediction_l1": 60.083228859373094
  },
  {
    "stage": 1,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 52.00267808422875,
    "target_l1": 82.56897704412154,
    "prediction_l1": 71.69812610843547
  },
  {
    "stage": 2,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 47.22417731117154,
    "target_l1": 82.56897704412154,
    "prediction_l1": 74.13998264844383
  },
  {
    "stage": 2,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.80286067314,
    "target_l1": 82.56897704412154,
    "prediction_l1": 60.083228859373094
  },
  {
    "stage": 2,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 46.50678446111878,
    "target_l1": 82.56897704412154,
    "prediction_l1": 70.91684305855108
  },
  {
    "stage": 3,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 6.6032641240438,
    "target_l1": 82.56897704412154,
    "prediction_l1": 80.55782091085916
  },
  {
    "stage": 3,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.80286067314,
    "target_l1": 82.56897704412154,
    "prediction_l1": 60.083228859373094
  },
  {
    "stage": 3,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 6.6032641240438,
    "target_l1": 82.56897704412154,
    "prediction_l1": 80.55782091085916
  }
]
```

Verified raw-target whole-vector scores:

```
[
  {
    "stage": 1,
    "original_wmape_percent": 54.073577880859375,
    "spatial_blend_wmape_percent": 53.73495864868164,
    "whole_vector_gain_points": 0.3386192321777344,
    "ordinary_original_wmape_percent": 63.821441650390625,
    "ordinary_blend_wmape_percent": 63.32201385498047,
    "sample_original_wmape_percent": 33.54447937011719,
    "sample_blend_wmape_percent": 33.54447937011719,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=a38cc02c2af7ab5c regenerated=a38cc02c2af7ab5c",
    "full_si_rans_bits_per_float_unchanged": "0.7727766637493849",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5117988932215859,
      0.07818958968638058,
      0.18278818084141848
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11805804073810577,
      0.03990955278277397,
      0.08873570710420609,
      0.01396111585199833
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.2645314525362196",
    "sample_prior_rate_bits_per_float_unchanged": "0.26066441647708416",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 5903579,
    "beta_artifact_hash": "286b50c30339ba56089229cf24a625c12221fb3fde212b055f9d4ac096340ba4"
  },
  {
    "stage": 2,
    "original_wmape_percent": 47.75978088378906,
    "spatial_blend_wmape_percent": 47.558807373046875,
    "whole_vector_gain_points": 0.2009735107421875,
    "ordinary_original_wmape_percent": 54.50965118408203,
    "ordinary_blend_wmape_percent": 54.21324920654297,
    "sample_original_wmape_percent": 33.54447937011719,
    "sample_blend_wmape_percent": 33.54447937011719,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=a38cc02c2af7ab5c regenerated=a38cc02c2af7ab5c",
    "full_si_rans_bits_per_float_unchanged": "0.7727766637493849",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5117988932215859,
      0.07818958968638058,
      0.18278818084141848
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11805804073810577,
      0.03990955278277397,
      0.08873570710420609,
      0.01396111585199833
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.2645314525362196",
    "sample_prior_rate_bits_per_float_unchanged": "0.26066441647708416",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 4635750,
    "beta_artifact_hash": "286b50c30339ba56089229cf24a625c12221fb3fde212b055f9d4ac096340ba4"
  },
  {
    "stage": 3,
    "original_wmape_percent": 34.71419143676758,
    "spatial_blend_wmape_percent": 34.71419143676758,
    "whole_vector_gain_points": 0.0,
    "ordinary_original_wmape_percent": 35.26961135864258,
    "ordinary_blend_wmape_percent": 35.26961135864258,
    "sample_original_wmape_percent": 33.54447937011719,
    "sample_blend_wmape_percent": 33.54447937011719,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=a38cc02c2af7ab5c regenerated=a38cc02c2af7ab5c",
    "full_si_rans_bits_per_float_unchanged": "0.7727766637493849",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5117988932215859,
      0.07818958968638058,
      0.18278818084141848
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11805804073810577,
      0.03990955278277397,
      0.08873570710420609,
      0.01396111585199833
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.2645314525362196",
    "sample_prior_rate_bits_per_float_unchanged": "0.26066441647708416",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 0,
    "beta_artifact_hash": "286b50c30339ba56089229cf24a625c12221fb3fde212b055f9d4ac096340ba4"
  }
]
```
