# Statistical relation of client deltas to decoder-side history

A model-free measurement of the assumption the LWZQ line rests on: that a client's next-round update
is predictable from side information the decoder actually holds. A boosting tree predicts one
element of one client's delta from that element's history; the side information is ablated from
thirty clients down to one; and each setup is probed at five points along its own training curve, so
predictability can be read *against* training stage rather than confounded with it.

## What the decoder is allowed to see

For target client `c` at round `r`, over a six-round history window:

- `c`'s own delta at rounds `r-6 … r-1` — 6 columns;
- each other client `j` in the side-information set, same six rounds — 6 columns each;
- each `j < c` at round `r` itself — 1 column each. Clients are decoded in rank order, so
  everything below the target's rank is already reconstructed when the target is decoded.

Ablation levels are 30, 25, 20, 15, 10, 5, 1 clients. The target client is always retained, so level
1 is own-history-only, and the levels are nested subsets of one seeded permutation.

## Setups

Fourteen, spanning architecture, dataset and input resolution. Three datasets appear twice — at
native resolution on ResNet-18's stock stride-2 stem, and resized to 32×32 on the CIFAR stem — which
separates resolution from content.

| key | model | dataset | input | params |
|---|---|---|---|---|
| `r18_svhn` | ResNet-18, stock stem | SVHN | 32 | 11,181,642 |
| `r18_cifar10` | ResNet-18, stock stem | CIFAR-10 | 32 | 11,181,642 |
| `r18c_cifar10` | ResNet-18, CIFAR stem | CIFAR-10 | 32 | 11,173,962 |
| `r18c_cifar100` | ResNet-18, CIFAR stem | CIFAR-100 | 32 | 11,220,132 |
| `r18c_mnist` | ResNet-18, CIFAR stem | MNIST | 32 | 11,173,962 |
| `r18_imagenette160` | ResNet-18, stock stem | Imagenette | 160 | 11,181,642 |
| `r18c_imagenette32` | ResNet-18, CIFAR stem | Imagenette | 32 | 11,173,962 |
| `r18_stl96` | ResNet-18, stock stem | STL-10 | 96 | 11,181,642 |
| `r18c_stl32` | ResNet-18, CIFAR stem | STL-10 | 32 | 11,173,962 |
| `r18_eurosat64` | ResNet-18, stock stem | EuroSAT | 64 | 11,181,642 |
| `r18c_eurosat32` | ResNet-18, CIFAR stem | EuroSAT | 32 | 11,173,962 |
| `vit2_cifar100` | first 2 blocks of ViT-B, patch 4 | CIFAR-100 | 32 | 14,342,500 |
| `vgg_cifar10` | VGG16 conv stack + linear head | CIFAR-10 | 32 | 14,719,818 |
| `bert4_20news` | pretrained `bert_uncased_L-4_H-256_A-4` | 20NEWS | seq 128 | 11,175,700 |

Each: 30 IID clients, 60 rounds, 5 local epochs, uncompressed. Local training is plain SGD at a
calibrated rate; the server applies FedAvgM momentum (β=0.9). Momentum deliberately lives only at
the server — a client-side buffer would autocorrelate consecutive deltas by construction and inflate
the very quantity being measured, and it is client-private state a decoder could never reconstruct.

Target clients are 5, 11, 17, 23, 29 — spaced across the decode order so each has a different amount
of same-round side information available.

## Running it

```bash
cd Experiments/statistical_relation_boosting/experiment

# 1. Pick each setup's learning rate (8-round trials over a per-family grid).
../../../.venv/bin/python calibrate_lr.py --device cuda:0 --setups r18_svhn r18_cifar10 ...

# 2. Train. Roughly 15-60 min per setup; spread them over both GPUs.
../../../.venv/bin/python run.py --setup r18_svhn --device cuda:0

# 3. Fit and plot.
../../../.venv/bin/python analyse.py
../../../.venv/bin/python within_param_check.py
../../../.venv/bin/python plot.py
```

`run.py` runs the federated loop in one process — rounds are synchronous and clients are independent
given the global model, so looping over clients is the same protocol as `run_fl.py`'s distributed
launch, which would need 31 CUDA processes and more host RAM than this machine has. Model, IID
partition, local training and FedAvg(M) all come from `FL_core`.

Whole deltas are never stored: 30 clients × 60 rounds × 11.2M float32 is ~80 GB per setup, and the
probe only ever reads per-element columns. `run.py` keeps a seeded uniform sample of 250k flat
indices — the same indices for every round and client — buffers every round in RAM, and writes only
the rounds the selected windows touch to `results/history/<setup>.npz` (~1 GB).

**The sample is float32 and must stay float32.** Deltas have median magnitude ~2e-7, which is inside
float16's subnormal range: casting flushes 8% of them to zero and moves `bits_gain` by up to 0.011.
The damage is worse at k=30 than k=1, i.e. it destroys precisely the weak cross-client signal this
experiment measures. Per-vector rescaling before the cast does not rescue it.

### Choosing the windows

Rather than fixed round numbers, `run.py` picks five target rounds by measured test accuracy: for
each of 20/40/60/80/100% of the run's own headroom above chance, the earliest round reaching that
threshold. An easy setup can cross most of its headroom before the first eligible round, so any
levels that collapse together are topped up with evenly spaced rounds — the recorded accuracies then
say how much of a trajectory there actually was.

## Outputs

`analyse.py` appends one row per fit to `results/predictability.csv` and skips rows already present,
so it is restartable. `bits_gain = 0.5·log2(var(y)/mse)` is the rate-equivalent framing this project
uses elsewhere: how many bits per element a perfect coder would save given that prediction.
`baseline_zero` and `baseline_persistence` rows give the trivial reference points, and
`target_accuracy` / `accuracy_frac` place each row on its run's training curve.

`within_param_check.py` repeats the k=30 against k=1 comparison inside each setup's largest
parameter tensor, where every element shares a scale, so the headline cannot be an artifact of the
tree reading an element's magnitude class off its own history.

## Layout

```text
experiment/
├── calibrate_lr.py        # per-setup learning-rate selection -> learning_rates.json
├── run.py                 # federated run + sampled delta history
├── analyse.py             # boosting-tree ablation sweep -> predictability.csv
├── within_param_check.py  # same comparison inside one parameter tensor
└── plot.py                # ablation curves and gain-vs-accuracy
results/
├── history/<setup>.npz
├── logs/<setup>.log
├── learning_rates.json
├── predictability.csv
├── within_parameter.csv
├── si_ablation.png
└── bits_vs_accuracy.png
report.md
```
