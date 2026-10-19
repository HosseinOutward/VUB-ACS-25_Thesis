# Spatial sample-neighbor prediction audit

Uses seed-43 raw current target only for held-out scoring. The neighbor predictor sees only the actual received sample reconstruction at sampled coordinates; it averages sampled values among the other eight positions in each independent 3×3 convolution kernel. Sample coordinates are never used as their own neighbors.

Included 1,220,608 independent 3×3 kernels across 16 convolution tensors; held-out unsampled positions: 7,448,559.

The neighbor-only row scores positions with at least one sampled neighbor. `neighbor_zero_fallback` scores every held-out position, assigning zero where the kernel has no received neighbor. `sample_layer_mean` uses the received sample's mean within each tensor.

```
[
  {
    "predictor": "neighbor",
    "coordinates": 5905725,
    "sampled_kernel_count": 1220608,
    "no_neighbor_coordinates": 1542834,
    "no_neighbor_fraction": 0.20713187611187614,
    "mean_neighbor_count": 1.4311554431915283,
    "correlation": 0.24930737717757823,
    "r2": -0.31039859866860464,
    "mae": 0.0005235095170325593,
    "wmape_percent": 151.02366065092278,
    "mean_abs_target": 0.0003466407281986119
  },
  {
    "predictor": "neighbor_zero_fallback",
    "coordinates": 7448559,
    "sampled_kernel_count": 1220608,
    "no_neighbor_coordinates": 1542834,
    "no_neighbor_fraction": 0.20713187611187614,
    "mean_neighbor_count": 1.4311554431915283,
    "correlation": 0.22703991494897696,
    "r2": -0.257431087365283,
    "mae": 0.00046895673018843356,
    "wmape_percent": 142.6601058668136,
    "mean_abs_target": 0.00032872310541129694
  },
  {
    "predictor": "zero",
    "coordinates": 7448559,
    "sampled_kernel_count": 1220608,
    "no_neighbor_coordinates": 1542834,
    "no_neighbor_fraction": 0.20713187611187614,
    "mean_neighbor_count": 1.4311554431915283,
    "correlation": NaN,
    "r2": -8.157855714441276e-05,
    "mae": 0.00032872310541129694,
    "wmape_percent": 100.0,
    "mean_abs_target": 0.00032872310541129694
  },
  {
    "predictor": "sample_layer_mean",
    "coordinates": 7448559,
    "sampled_kernel_count": 1220608,
    "no_neighbor_coordinates": 1542834,
    "no_neighbor_fraction": 0.20713187611187614,
    "mean_neighbor_count": 1.4311554431915283,
    "correlation": 0.016893334147975284,
    "r2": 0.0002761640705010171,
    "mae": 0.0003301362736963024,
    "wmape_percent": 100.42989624451171,
    "mean_abs_target": 0.00032872310541129694
  }
]
```
