# Sample-fitted spatial blend probe

The radius-1 predictor averages decoded sample labels at other positions in the same finite 3×3 kernel. Interior, edge, and corner positions have 8, 5, or 3 possible neighbors. A separate beta per parameter tensor and decoded stage is fitted by L1 on 4,096 received sample labels against the old S decoder output at those sample coordinates. It is validated on a separate 4,096 sample labels per tensor. The raw target is not used in this beta fit or sample validation.
The sample-neighbor context always contains all received labels, but each prediction excludes the label at its own coordinate. No coordinates without a received spatial neighbor are modified. Raw-target scoring follows exact full-vector re-encoding and requires its rANS symbol digest to match the saved payload. The post-decoder blend changes no symbol, prior or payload; sample coordinates remain unchanged.

Artifact provenance:
```json
{
  "sample_manifest_hash": "925586a4d94beea71972b5059e93935e5f823a2f2052aaf81c7fc9fe754a7055",
  "sample_indices_hash": "29dabb2c9ff0663551dedd23b1b6531a6ce363af9637d8f0a1197e87f80fe616",
  "sample_bins_hash": "7f200e597b2717ab94ff3dbeb4f83b772fa54cbd105d73a7325ac00173591ed4",
  "saved_s_weights_hash": "53f90c12385be9df555314dc0368bd646f84a3914d994d1888623caaa2598fa9",
  "beta_artifact_hash": "3486ff829e4771afa21badf79beb28c8c828d88a583f55d43caefa9f16347c89",
  "probe_source_hash": "c38f512065072ee3079f80f06e1f642bec51fd643d8fa74ca850070429cd6c57",
  "sample_context_count": 5061998,
  "sample_context_max_count": 15719637,
  "sample_context_coverage_fraction": 0.32201748679056647,
  "source_vector_hash": "7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3"
}
```

```
[
  {
    "stage": 1,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 56.16588175918124,
    "target_l1": 82.69434636057001,
    "prediction_l1": 83.487151906848
  },
  {
    "stage": 1,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.43481678711866,
    "target_l1": 82.69434636057001,
    "prediction_l1": 59.537149308364796
  },
  {
    "stage": 1,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 53.87050155639607,
    "target_l1": 82.69434636057001,
    "prediction_l1": 75.95249987094118
  },
  {
    "stage": 2,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 50.46188147318208,
    "target_l1": 82.69434636057001,
    "prediction_l1": 80.77956373072573
  },
  {
    "stage": 2,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.43481678711866,
    "target_l1": 82.69434636057001,
    "prediction_l1": 59.537149308364796
  },
  {
    "stage": 2,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 48.70787176516476,
    "target_l1": 82.69434636057001,
    "prediction_l1": 74.61505531776595
  },
  {
    "stage": 3,
    "predictor": "old",
    "coordinates": 65536,
    "wmape_percent": 5.838155435402468,
    "target_l1": 82.69434636057001,
    "prediction_l1": 81.77440862114094
  },
  {
    "stage": 3,
    "predictor": "neighbor",
    "coordinates": 65536,
    "wmape_percent": 126.43481678711866,
    "target_l1": 82.69434636057001,
    "prediction_l1": 59.537149308364796
  },
  {
    "stage": 3,
    "predictor": "blended",
    "coordinates": 65536,
    "wmape_percent": 5.8381647492893425,
    "target_l1": 82.69434636057001,
    "prediction_l1": 81.77423980969675
  }
]
```

Verified raw-target whole-vector scores:

```
[
  {
    "stage": 1,
    "original_wmape_percent": 54.78169250488281,
    "spatial_blend_wmape_percent": 54.14892578125,
    "whole_vector_gain_points": 0.6327667236328125,
    "ordinary_original_wmape_percent": 64.72667694091797,
    "ordinary_blend_wmape_percent": 63.7934455871582,
    "sample_original_wmape_percent": 33.83744812011719,
    "sample_blend_wmape_percent": 33.83744812011719,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=b9797d880143b9b0 regenerated=b9797d880143b9b0",
    "full_si_rans_bits_per_float_unchanged": "0.7659640686045932",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5052567413623151,
      0.07817814235154372,
      0.1825291848907343
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11802437901496887,
      0.0399041585624218,
      0.08877093344926834,
      0.0068136947229504585
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.258102343108463",
    "sample_prior_rate_bits_per_float_unchanged": "0.25351316574960947",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 4637368,
    "beta_artifact_hash": "3486ff829e4771afa21badf79beb28c8c828d88a583f55d43caefa9f16347c89"
  },
  {
    "stage": 2,
    "original_wmape_percent": 48.225852966308594,
    "spatial_blend_wmape_percent": 47.81388854980469,
    "whole_vector_gain_points": 0.41196441650390625,
    "ordinary_original_wmape_percent": 55.057918548583984,
    "ordinary_blend_wmape_percent": 54.45033264160156,
    "sample_original_wmape_percent": 33.83744812011719,
    "sample_blend_wmape_percent": 33.83744812011719,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=b9797d880143b9b0 regenerated=b9797d880143b9b0",
    "full_si_rans_bits_per_float_unchanged": "0.7659640686045932",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5052567413623151,
      0.07817814235154372,
      0.1825291848907343
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11802437901496887,
      0.0399041585624218,
      0.08877093344926834,
      0.0068136947229504585
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.258102343108463",
    "sample_prior_rate_bits_per_float_unchanged": "0.25351316574960947",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 4637368,
    "beta_artifact_hash": "3486ff829e4771afa21badf79beb28c8c828d88a583f55d43caefa9f16347c89"
  },
  {
    "stage": 3,
    "original_wmape_percent": 34.80936813354492,
    "spatial_blend_wmape_percent": 34.8093147277832,
    "whole_vector_gain_points": 5.340576171875e-05,
    "ordinary_original_wmape_percent": 35.270870208740234,
    "ordinary_blend_wmape_percent": 35.270790100097656,
    "sample_original_wmape_percent": 33.83744812011719,
    "sample_blend_wmape_percent": 33.83744812011719,
    "sample_coordinates_unchanged": true,
    "received_symbol_digest": "header=b9797d880143b9b0 regenerated=b9797d880143b9b0",
    "full_si_rans_bits_per_float_unchanged": "0.7659640686045932",
    "full_si_rans_stage_rates_bits_per_float_unchanged": [
      0.5052567413623151,
      0.07817814235154372,
      0.1825291848907343
    ],
    "sample_rans_stage_rates_bits_per_float_unchanged": [
      0.11802437901496887,
      0.0399041585624218,
      0.08877093344926834,
      0.0068136947229504585
    ],
    "sample_coder_rate_bits_per_float_unchanged": "0.258102343108463",
    "sample_prior_rate_bits_per_float_unchanged": "0.25351316574960947",
    "sample_coder_overhead_rate_bits_per_float_unchanged": "0.005881783730868865",
    "modified_unsampled_coordinate_count": 316686,
    "beta_artifact_hash": "3486ff829e4771afa21badf79beb28c8c828d88a583f55d43caefa9f16347c89"
  }
]
```
