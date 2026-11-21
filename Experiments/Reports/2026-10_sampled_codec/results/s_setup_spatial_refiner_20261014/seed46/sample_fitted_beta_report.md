# Sample-fitted spatial blend probe

The radius-1 predictor averages decoded sample labels at other positions in the same finite 3×3 kernel. Interior, edge, and corner positions have 8, 5, or 3 possible neighbors. A separate beta per parameter tensor and decoded stage is fitted by L1 on 4,096 received sample labels against the old S decoder output at those sample coordinates. It is validated on a separate 4,096 sample labels per tensor. The raw target is not used in this beta fit or sample validation.
The sample-neighbor context always contains all received labels, but each prediction excludes the label at its own coordinate. No coordinates without a received spatial neighbor are modified. Raw-target scoring follows exact full-vector re-encoding and requires its rANS symbol digest to match the saved payload. The post-decoder blend changes no symbol, prior or payload; sample coordinates remain unchanged.

Artifact provenance:
```json
{
  "sample_manifest_hash": "984dd273a6df5e93c14ae8b8a959c3eeab63d94f251648b258a27051f06dff22",
  "sample_indices_hash": "34c181518b48f050970ec81c0e8b90e17321a3fad0f1533a2972f8ae4c9d3fc4",
  "sample_bins_hash": "d179ba04bf4014e74030ac17b68e44fc58d286b6989b08a4be283ec0d5fe6c17",
  "saved_s_weights_hash": "4b01d75026966f9a0580aba7839f49fc3eac522d8bdcb5537dd0a2f4ddc7cee0",
  "beta_artifact_hash": "738dcc1ec293406c7955500df72af08df22be19ec53b1366e704231043093b62",
  "probe_source_hash": "c38f512065072ee3079f80f06e1f642bec51fd643d8fa74ca850070429cd6c57",
  "sample_context_count": 5061972,
  "sample_context_max_count": 15720178,
  "sample_context_coverage_fraction": 0.32200475083679075,
  "source_vector_hash": "7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3"
}
```

```
[
  {
    "stage": 1,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 58.657702112291794,
    "target_l1": 83.16700321406873,
    "prediction_l1": 86.78708258638
  },
  {
    "stage": 1,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.60561050465772,
    "target_l1": 83.16700321406873,
    "prediction_l1": 60.033531766633075
  },
  {
    "stage": 1,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 55.27783596068001,
    "target_l1": 83.16700321406873,
    "prediction_l1": 76.92984741520172
  },
  {
    "stage": 2,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 51.46748471862154,
    "target_l1": 83.16700321406873,
    "prediction_l1": 81.67939962683204
  },
  {
    "stage": 2,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.60561050465772,
    "target_l1": 83.16700321406873,
    "prediction_l1": 60.033531766633075
  },
  {
    "stage": 2,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 49.29832720893205,
    "target_l1": 83.16700321406873,
    "prediction_l1": 74.62442651394812
  },
  {
    "stage": 3,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 7.132339331086225,
    "target_l1": 83.16700321406873,
    "prediction_l1": 84.2163004377735
  },
  {
    "stage": 3,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.60561050465772,
    "target_l1": 83.16700321406873,
    "prediction_l1": 60.033531766633075
  },
  {
    "stage": 3,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 6.943395023934166,
    "target_l1": 83.16700321406873,
    "prediction_l1": 83.44027481428789
  }
]
```

Verified raw-target whole-vector scores:

```
[
  {
    "stage": 1,
    "original_wmape_percent": 55.12196350097656,
    "spatial_blend_wmape_percent": 54.2574348449707,
    "whole_vector_gain_points": 0.8645286560058594,
    "ordinary_original_wmape_percent": 65.4444580078125,
    "ordinary_blend_wmape_percent": 64.16943359375,
    "sample_original_wmape_percent": 33.38266372680664,
    "sample_blend_wmape_percent": 33.38266372680664,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=4b099da1104bea52 regenerated=4b099da1104bea52",
    "full_si_rans_bits_per_float_unchanged": "0.7717821765354319",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5107257055806294,
      0.07814666218074233,
      0.18290980877406018
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11811458319425583,
      0.03990939259529114,
      0.08878587186336517,
      0.012358780018985271
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.26371153717852885",
    "sample_prior_rate_bits_per_float_unchanged": "0.2591686276718974",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 4636867,
    "beta_artifact_hash": "738dcc1ec293406c7955500df72af08df22be19ec53b1366e704231043093b62"
  },
  {
    "stage": 2,
    "original_wmape_percent": 48.346649169921875,
    "spatial_blend_wmape_percent": 47.85253143310547,
    "whole_vector_gain_points": 0.49411773681640625,
    "ordinary_original_wmape_percent": 55.45201110839844,
    "ordinary_blend_wmape_percent": 54.72327423095703,
    "sample_original_wmape_percent": 33.38266372680664,
    "sample_blend_wmape_percent": 33.38266372680664,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=4b099da1104bea52 regenerated=4b099da1104bea52",
    "full_si_rans_bits_per_float_unchanged": "0.7717821765354319",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5107257055806294,
      0.07814666218074233,
      0.18290980877406018
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11811458319425583,
      0.03990939259529114,
      0.08878587186336517,
      0.012358780018985271
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.26371153717852885",
    "sample_prior_rate_bits_per_float_unchanged": "0.2591686276718974",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 4636867,
    "beta_artifact_hash": "738dcc1ec293406c7955500df72af08df22be19ec53b1366e704231043093b62"
  },
  {
    "stage": 3,
    "original_wmape_percent": 34.85340118408203,
    "spatial_blend_wmape_percent": 34.78919982910156,
    "whole_vector_gain_points": 0.06420135498046875,
    "ordinary_original_wmape_percent": 35.5517463684082,
    "ordinary_blend_wmape_percent": 35.45705795288086,
    "sample_original_wmape_percent": 33.38266372680664,
    "sample_blend_wmape_percent": 33.38266372680664,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=4b099da1104bea52 regenerated=4b099da1104bea52",
    "full_si_rans_bits_per_float_unchanged": "0.7717821765354319",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5107257055806294,
      0.07814666218074233,
      0.18290980877406018
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11811458319425583,
      0.03990939259529114,
      0.08878587186336517,
      0.012358780018985271
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.26371153717852885",
    "sample_prior_rate_bits_per_float_unchanged": "0.2591686276718974",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 5905292,
    "beta_artifact_hash": "738dcc1ec293406c7955500df72af08df22be19ec53b1366e704231043093b62"
  }
]
```
