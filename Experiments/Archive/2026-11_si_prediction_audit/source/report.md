# Does cross-client history predict the next round's delta?

A boosting tree predicts one element of one client's update from that element's history, and the
side information is ablated from thirty clients down to one. The point is to measure, without any
codec in the way, how much of a delta is recoverable from what the decoder actually holds — and how
much of that comes from *other* clients rather than the target's own past.

**Headline: it depends entirely on the setup.** Own history alone is worth 0.26–0.37 bits per
element everywhere. Adding twenty-nine other clients' histories is worth another 39% on
CIFAR-100, 9–12% on SVHN, and nothing at all (0.4–2.9%) on the pretrained BERT.

## Setups

30 IID clients, 22 rounds, 5 local epochs, uncompressed, SGD. All three models are ~11.2M
parameters by construction, so per-element numbers are comparable.

| setup | model | dataset | params | lr | test acc @ round 21 (chance) |
|---|---|---|---|---|---|
| `r18_svhn` | ResNet-18, torchvision stem | SVHN | 11,181,642 | 1e-3 | 72.9% (10%) |
| `r18c_cifar100` | ResNet-18, 3×3 stride-1 stem, no max-pool | CIFAR-100 | 11,220,132 | 1e-3 | 5.9% (1%) |
| `bert4_20news` | pretrained `google/bert_uncased_L-4_H-256_A-4`, seq 128, fresh head | 20NEWS | 11,175,700 | 2e-2 | 62.6% (5%) |

Two windows: history rounds 5–10 → target 11, and 15–20 → target 21. Target clients 5, 11, 17, 23,
29. 1M sampled elements per setup, 300k train / 100k test. 210 tree fits, 7.8 minutes total.

Metric is `bits_gain = 0.5·log2(var(y)/mse)` — the per-element rate an ideal coder would save given
that prediction.

## Result

![side-information ablation](results/si_ablation.png)

Mean over the five target clients:

| setup | window | k=1 (own only) | k=5 | k=10 | k=30 (all) | k=30 − k=1 | relative |
|---|---|---|---|---|---|---|---|
| `r18_svhn` | 5–10 | 0.2815 | 0.3040 | 0.3070 | 0.3160 | +0.0345 | +12.2% |
| `r18_svhn` | 15–20 | 0.3585 | 0.3833 | 0.3833 | 0.3905 | +0.0320 | +8.9% |
| `r18c_cifar100` | 5–10 | 0.3612 | 0.4493 | 0.4755 | 0.5016 | +0.1404 | **+38.9%** |
| `r18c_cifar100` | 15–20 | 0.3671 | 0.4625 | 0.4963 | 0.5145 | +0.1474 | **+40.2%** |
| `bert4_20news` | 5–10 | 0.2916 | 0.2958 | 0.2961 | 0.3000 | +0.0084 | +2.9% |
| `bert4_20news` | 15–20 | 0.2600 | 0.2605 | 0.2602 | 0.2612 | +0.0011 | +0.4% |

Three things to take from it:

1. **Own history carries most of the signal everywhere**, and it is not a trivial signal — the
   `baseline_persistence` row (predict the target's previous round directly) scores 0.01–0.05 bits
   on the ResNets and is *negative* on BERT, i.e. worse than predicting zero. The delta does not
   repeat; the tree is reading something across six rounds that a single lag does not give.
2. **Cross-client history pays on CIFAR-100 and essentially nowhere else.** The CIFAR curve is
   monotone and still climbing at k=30. The BERT curve is flat within fit noise.
3. **Diminishing returns are steep even where it pays.** On CIFAR-100, five clients already buy 63%
   of the full thirty-client gain and ten buy 81%. Nothing here argues for keeping all thirty
   histories at the decoder.

In 4 of 30 target-client cases k=30 scored marginally *below* k=1; all four are in `bert4_20news`
and `r18_svhn` where the true gain is ~0, so they are fit noise, not an inversion.

## Is it just layer scale?

Element variance spans orders of magnitude between parameter tensors, so a tree fitted across the
whole flat vector could score well merely by reading an element's magnitude class off its own
history — "this one lives in a high-variance layer" — without predicting anything round-specific.
`within_param_check.py` repeats the extremes inside the single largest parameter tensor, where that
shortcut is unavailable:

| setup | parameter | target round | k=1 | k=30 | k=30 − k=1 |
|---|---|---|---|---|---|
| `r18_svhn` | `layer4.1.conv1.weight` | 11 | 0.5320 | 0.5477 | +0.0158 |
| `r18_svhn` | `layer4.1.conv1.weight` | 21 | 0.5497 | 0.5496 | −0.0001 |
| `r18c_cifar100` | `layer4.1.conv2.weight` | 11 | 0.8632 | 0.9577 | +0.0945 |
| `r18c_cifar100` | `layer4.1.conv2.weight` | 21 | 0.8371 | 0.9347 | +0.0976 |
| `bert4_20news` | `word_embeddings.weight` | 11 | 0.3448 | 0.3197 | −0.0251 |
| `bert4_20news` | `word_embeddings.weight` | 21 | 0.2872 | 0.2867 | −0.0005 |

Predictability is *higher* inside one tensor than across the whole vector, not lower — scale
heterogeneity was diluting the measurement, not creating it. The cross-client pattern survives
unchanged: CIFAR-100 gains ~0.095 bits, SVHN nothing, BERT slightly negative.

## Reading the split

The obvious correlate of the split is how far into training each setup is. CIFAR-100 at lr 1e-3 is
still in the early regime (5.9% accuracy, loss falling monotonically from 4.68 to 4.36); every
client is descending the same steep shared gradient, so one client's update genuinely informs
another's. SVHN (72.9%) and the pretrained BERT (62.6%, encoder starting near a good optimum) are
closer to convergence, where each client's delta is dominated by its own minibatch noise and the
shared component has mostly been consumed.

That is a hypothesis consistent with the data, not something this experiment establishes — training
stage is confounded with model, dataset and task here. Testing it properly means measuring one setup
at several points along its own training curve.

For the LWZQ line the practical reading is narrower and safer: **cross-worker side information is
not reliably worth its cost.** On two of three realistic setups it buys under 3–12%, matching the
2–3.5% seen in the earlier element-level O-vs-T comparison. Where it does pay, most of the payoff
is in the first five neighbours.

## Caveats

- `bits_gain` is what an *ideal* coder would save given this predictor. A real conditional entropy
  coder gets less, and a boosting tree is a lower bound on what is predictable in principle.
- The ablation bundles same-round decoded neighbours (clients below the target's rank, available
  because decoding is in rank order) into the level, rather than isolating them. The gain does not
  track decode rank — client 5, with five same-round columns, gains as much as client 29 with
  twenty-nine — so those columns are not what is driving the CIFAR-100 result. `n_same_round_cols`
  is recorded per row if this is worth separating properly.
- `run.py` simulates the federated loop in one process rather than launching 31. The protocol is
  identical (same model, IID partition, local training, FedAvg, per-client BatchNorm state) but the
  RNG stream is not, so round-by-round accuracies will not match older distributed logs.
- One seed per setup. The five target clients give a spread but not a confidence interval.
- HistGradientBoosting's early stopping uses an absolute `tol`; on targets of magnitude ~1e-4 it
  stops after ten iterations and reports k=1 as *better* than k=30. The sweep fits a unit-variance
  target so each configuration reaches its own optimum. Anything rerunning this must keep that.
