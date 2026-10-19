# Sample-fitted spatial blend probe

The radius-1 predictor averages decoded sample labels at other positions in the same finite 3×3 kernel. Interior, edge, and corner positions have 8, 5, or 3 possible neighbors. A separate beta per parameter tensor and decoded stage is fitted by L1 on 4,096 received sample labels against the old S decoder output at those sample coordinates. It is validated on a separate 4,096 sample labels per tensor. The raw target is not used in this beta fit or sample validation.
The sample-neighbor context always contains all received labels, but each prediction excludes the label at its own coordinate. No coordinates without a received spatial neighbor are modified. Raw-target scoring follows exact full-vector re-encoding and requires its rANS symbol digest to match the saved payload. The post-decoder blend changes no symbol, prior or payload; sample coordinates remain unchanged.

Artifact provenance:
```json
{
  "sample_manifest_hash": "6089314455341ff02fe9de3f255fee38d342daf8434590d9cdd81ee58739c4b9",
  "sample_indices_hash": "d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15",
  "sample_bins_hash": "3d8b2a9986a777365f30c92748a6f8e2ba28d07b0da92c8baa6b86f368be7818",
  "saved_s_weights_hash": "d970ac9f7e90880c5da0f150c63a7e4a8b1fa6ac3388cc7add065e3c0d5d75d6",
  "beta_artifact_hash": "de1d2c51aae9cf1ffa6e33beb6af3fc3b455fc1b81dffecd410bfe1ecc8c055e",
  "probe_source_hash": "564d46a13b9f0746bc2889005c665df6550792199e48978113faf8775fc3ec3e",
  "sample_context_count": 5056114,
  "sample_context_max_count": 15716160,
  "sample_context_coverage_fraction": 0.3217143373444913,
  "source_vector_hash": "7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3"
}
```

```
[
  {
    "stage": 1,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 55.98466080211371,
    "target_l1": 83.12938268869539,
    "prediction_l1": 83.61809490645692
  },
  {
    "stage": 1,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.45299037575407,
    "target_l1": 83.12938268869539,
    "prediction_l1": 59.568005362904415
  },
  {
    "stage": 1,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 54.12655087440038,
    "target_l1": 83.12938268869539,
    "prediction_l1": 76.39110211946593
  },
  {
    "stage": 2,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 49.17899923652098,
    "target_l1": 83.12938268869539,
    "prediction_l1": 76.88774045018721
  },
  {
    "stage": 2,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.45299037575407,
    "target_l1": 83.12938268869539,
    "prediction_l1": 59.568005362904415
  },
  {
    "stage": 2,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 48.045781714778784,
    "target_l1": 83.12938268869539,
    "prediction_l1": 71.9449338185872
  },
  {
    "stage": 3,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 6.778881110682899,
    "target_l1": 83.12938268869539,
    "prediction_l1": 80.89612257956452
  },
  {
    "stage": 3,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.45299037575407,
    "target_l1": 83.12938268869539,
    "prediction_l1": 59.568005362904415
  },
  {
    "stage": 3,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 6.778881110682899,
    "target_l1": 83.12938268869539,
    "prediction_l1": 80.89612257956452
  }
]
```

Verified raw-target whole-vector scores:

```
[
  {
    "stage": 1,
    "original_wmape_percent": 54.79572296142578,
    "spatial_blend_wmape_percent": 54.18505096435547,
    "whole_vector_gain_points": 0.6106719970703125,
    "ordinary_original_wmape_percent": 64.91867065429688,
    "ordinary_blend_wmape_percent": 64.0180435180664,
    "sample_original_wmape_percent": 33.47665786743164,
    "sample_blend_wmape_percent": 33.47665786743164,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=b9093c3f38bcb898 regenerated=b9093c3f38bcb898",
    "full_si_rans_bits_per_float_unchanged": "0.771624775681425",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.510694225409828,
      0.07826399736282023,
      0.1826665529087767
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11793486773967743,
      0.03976411372423172,
      0.08873921632766724,
      0.01259377971291542
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.2634883141492099",
    "sample_prior_rate_bits_per_float_unchanged": "0.2590319775044918",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 4637496,
    "beta_artifact_hash": "de1d2c51aae9cf1ffa6e33beb6af3fc3b455fc1b81dffecd410bfe1ecc8c055e"
  },
  {
    "stage": 2,
    "original_wmape_percent": 47.95783615112305,
    "spatial_blend_wmape_percent": 47.658721923828125,
    "whole_vector_gain_points": 0.2991142272949219,
    "ordinary_original_wmape_percent": 54.83394241333008,
    "ordinary_blend_wmape_percent": 54.392822265625,
    "sample_original_wmape_percent": 33.47665786743164,
    "sample_blend_wmape_percent": 33.47665786743164,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=b9093c3f38bcb898 regenerated=b9093c3f38bcb898",
    "full_si_rans_bits_per_float_unchanged": "0.771624775681425",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.510694225409828,
      0.07826399736282023,
      0.1826665529087767
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11793486773967743,
      0.03976411372423172,
      0.08873921632766724,
      0.01259377971291542
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.2634883141492099",
    "sample_prior_rate_bits_per_float_unchanged": "0.2590319775044918",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 4637496,
    "beta_artifact_hash": "de1d2c51aae9cf1ffa6e33beb6af3fc3b455fc1b81dffecd410bfe1ecc8c055e"
  },
  {
    "stage": 3,
    "original_wmape_percent": 34.64989471435547,
    "spatial_blend_wmape_percent": 34.64989471435547,
    "whole_vector_gain_points": 0.0,
    "ordinary_original_wmape_percent": 35.206993103027344,
    "ordinary_blend_wmape_percent": 35.206993103027344,
    "sample_original_wmape_percent": 33.47665786743164,
    "sample_blend_wmape_percent": 33.47665786743164,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=b9093c3f38bcb898 regenerated=b9093c3f38bcb898",
    "full_si_rans_bits_per_float_unchanged": "0.771624775681425",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.510694225409828,
      0.07826399736282023,
      0.1826665529087767
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11793486773967743,
      0.03976411372423172,
      0.08873921632766724,
      0.01259377971291542
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.2634883141492099",
    "sample_prior_rate_bits_per_float_unchanged": "0.2590319775044918",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 0,
    "beta_artifact_hash": "de1d2c51aae9cf1ffa6e33beb6af3fc3b455fc1b81dffecd410bfe1ecc8c055e"
  }
]
```
