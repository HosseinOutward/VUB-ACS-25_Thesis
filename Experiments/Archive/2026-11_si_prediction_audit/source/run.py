"""Train an uncompressed federated run and keep a fixed random sample of every client delta.

Storing whole deltas is not an option here: 30 clients x 60 rounds x 11.2M float32 is ~80 GB per
setup. The predictability probe only ever reads per-element columns, so this keeps a seeded uniform
sample of flat parameter indices - the same indices for every round and client.

The prediction windows are chosen by *measured test accuracy* rather than fixed round numbers, so
predictability can be read against training stage. That is only knowable once the run ends, so every
round is buffered to a scratch memmap and only the rounds the selected windows touch are copied into
the archive. float32 throughout: deltas have median magnitude ~2e-7, which float16 cannot hold
without flushing 8% of them to zero, and the damage falls hardest on the weak cross-client columns
this experiment exists to measure.

Alongside the samples the run records, per client-round, the per-slice (scale, center) that the
Wyner-Ziv quantizer would derive - `normalization_params` over `sd_manager.get_slices()`. The
analysis applies them, so it measures what the codec sees rather than the raw delta. Normalisation
layers are excluded from sampling: their affine parameters are tiny and sometimes exactly constant,
which makes that estimator's scale underflow.

The federated loop runs in a single process. Rounds are synchronous and clients are independent
given the global model, so looping over clients is the same protocol as `run_fl.py`'s distributed
launch, which would need 31 CUDA processes and more host RAM than this machine has. Everything that
defines the protocol - model, IID partition, local training, FedAvg(M) - is imported from `FL_core`.
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Final

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from FL_code.FL_core.client import _train_client_update  # noqa: E402
from FL_code.cancer_protocol.wz_quantizer import normalization_params  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse import FIELDS, normalise, target_clients, window_rows  # noqa: E402
from FL_code.FL_core.dataset import (  # noqa: E402
    GROUP_FIELD, create_dataloader, precompute_dataset_to_shared)
from FL_code.FL_core.models import initialize_model  # noqa: E402
from FL_code.FL_core.utils import (  # noqa: E402
    StateDictManager,
    evaluate,
    format_metrics,
    recalibrate_batchnorm,
    set_global_seed,
)
from FL_code.run_fl import FLConfig  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


@dataclass(frozen=True)
class Setup:
    """One model/dataset/resolution pairing to probe, with the knobs that differ between them."""

    model_name: str
    dataset_name: str
    image_size: int
    batch_size: int
    lr: float  # fallback; `results/learning_rates.json` overrides it when present
    non_iid: bool = False  # uneven split across clients instead of the IID stride
    # Per-setup FedAvgM beta, below the --server-momentum flag and above the 0.9 default. Only the
    # LSTM needs it: 0.9 amplifies the aggregate about tenfold, which every conv setup absorbs and
    # a recurrent language model does not.
    server_momentum: float | None = None


SETUPS: Final[dict[str, Setup]] = {
    "r18_svhn": Setup("resnet18", "SVHN", 32, 128, 0.1),
    # The stem that belongs on a 32x32 input. The stock ImageNet stem downsamples 4x before layer1
    # ever sees the image, which is what wrecked `r18_cifar10` and leaves `r18_svhn` with the highest
    # target variance of any run that still passes as sane.
    "r18c_svhn": Setup("resnet18_cifar", "SVHN", 32, 128, 0.1),
    "r18_cifar10": Setup("resnet18", "CIFAR10", 32, 128, 0.1),
    "r18c_cifar10": Setup("resnet18_cifar", "CIFAR10", 32, 128, 0.1),
    "r18c_cifar100": Setup("resnet18_cifar", "CIFAR100", 32, 128, 0.1),
    "r18c_mnist": Setup("resnet18_cifar", "MNIST", 32, 128, 0.1),
    "r18_imagenette160": Setup("resnet18", "IMAGENETTE", 160, 64, 0.1),
    "r18c_imagenette32": Setup("resnet18_cifar", "IMAGENETTE", 32, 64, 0.1),
    "r18_stl96": Setup("resnet18", "STL10", 96, 64, 0.1),
    "r18c_stl32": Setup("resnet18_cifar", "STL10", 32, 64, 0.1),
    "r18_eurosat64": Setup("resnet18", "EUROSAT", 64, 128, 0.1),
    # Non-IID twins of the two above. Neither dataset carries client ids, so the split is a
    # Dirichlet label skew rather than FEMNIST's real writers - synthetic, but it moves the label
    # distribution, which is what FEMNIST's writer split turned out not to do.
    "r18_imagenette160_noniid": Setup("resnet18", "IMAGENETTE", 160, 64, 0.1, non_iid=True),
    "r18_eurosat64_noniid": Setup("resnet18", "EUROSAT", 64, 128, 0.1, non_iid=True),
    "r18c_eurosat32": Setup("resnet18_cifar", "EUROSAT", 32, 128, 0.1),
    "vit2_cifar100": Setup("vit_b2_p4", "CIFAR100", 32, 128, 0.03),
    "vgg_cifar10": Setup("vgg16_conv", "CIFAR10", 32, 128, 0.03),
    "bert4_20news": Setup("bert", "20NEWS", 32, 32, 0.02),
    # Small nets: ResNet-56 is 855,770 parameters, an order below the rest of the sweep.
    "r56_cifar10": Setup("resnet56", "CIFAR10", 32, 128, 0.03),
    "r56_svhn": Setup("resnet56", "SVHN", 32, 128, 0.1),
    "r56_mnist": Setup("resnet56", "MNIST", 32, 128, 0.1),
    "r56_femnist": Setup("resnet56", "FEMNIST", 32, 128, 0.1),
    "r56_femnist_nat": Setup("resnet56", "FEMNIST", 32, 128, 0.1, non_iid=True),
    # MobileNetV2 at 2.24M sits in the gap between ResNet-56's 0.86M and ResNet-18's 11.17M, and
    # these are the three datasets that already carry both of those - so each becomes a three-point
    # capacity ladder under a fourth architecture. MNIST matters most: it is the strongest result
    # anywhere in the sweep (agreement 0.57, +96% from cross-client side information), and a third
    # model on it is what separates "MNIST is predictable" from "an 11M net on MNIST is". lr 0.03
    # throughout, the rate `mobilenet_cifar10` reached 82% on; the ResNets' 0.1 is a rate for a
    # plain residual stack, not for depthwise separable convolutions with this many BN layers.
    "mobilenet_cifar10": Setup("mobilenet_v2_cifar", "CIFAR10", 32, 128, 0.03),
    "mobilenet_svhn": Setup("mobilenet_v2_cifar", "SVHN", 32, 128, 0.03),
    "mobilenet_mnist": Setup("mobilenet_v2_cifar", "MNIST", 32, 128, 0.03),
    # The big pairing: most parameters on the largest image dataset. 64px, not the 128 the model
    # would prefer: the dataset is precomputed into one shared float tensor, and 75,750 images at
    # 128px is 13.9 GiB against 10 GiB of usable memory here.
    "r50_food101": Setup("resnet50", "FOOD101", 64, 64, 0.03),
    # ImageNet, as close as this machine reaches it: Tiny-ImageNet is 100k ImageNet images over 200
    # classes at a native 64px. Full ImageNet-1k is a 366 GiB shared tensor at 160px against 25 GiB
    # of RAM, and 150 GiB of raw data against 37 GiB of disk. Three model scales on identical data -
    # 2.48M, 11.28M, 23.92M - each on its stock ImageNet stem, so what varies across them is
    # capacity and not the stride schedule.
    "mobilenet_tinyimagenet64": Setup("mobilenet_v2", "TINYIMAGENET", 64, 128, 0.03),
    "r18_tinyimagenet64": Setup("resnet18", "TINYIMAGENET", 64, 128, 0.1),
    "r50_tinyimagenet64": Setup("resnet50", "TINYIMAGENET", 64, 64, 0.03),
    # ViT on a dataset it can actually fit, and one already carrying two CNN scales - `r56_svhn` at
    # 0.86M and `r18c_svhn` at 11.17M - so this completes an architecture axis on fixed data.
    "vit2_svhn": Setup("vit_b2_p4", "SVHN", 32, 128, 0.03),
    # Text: DistilBERT whole, 66M parameters.
    "distilbert_agnews": Setup("distilbert", "AGNEWS", 32, 32, 0.02),
    # A third task for the text model: ontology class rather than news topic or tweet sentiment.
    # It turned out to be a dead end - see `distilbert_yelp5` below - and is kept only as the
    # converged-regime control it accidentally became.
    "distilbert_dbpedia": Setup("distilbert", "DBPEDIA", 32, 32, 0.02),
    # Pretrained DistilBERT solves both of the topic tasks inside round 0 - AG News at 90.4% and
    # DBpedia at 98.98% against 93.5% and 99.0% final - so every window samples a converged model
    # and client agreement wanders upwards instead of decaying, the opposite of every conv setup.
    # Yelp's five-star ordinal task is the text analogue of those: neighbouring stars genuinely
    # overlap, a fully fine-tuned DistilBERT tops out near 65%, and the run spends its rounds
    # training rather than idling.
    "distilbert_yelp5": Setup("distilbert", "YELP5", 32, 32, 0.02),
    # The other way out of the same problem: keep the easy task and remove the pretraining. This is
    # the 11.17M four-layer encoder from `bert4_20news` on AG News - the dataset four times larger
    # than 20NEWS, and the one where the saturation was measured - with its weights randomly
    # initialized. Against `distilbert_agnews` on identical data it separates "pretrained and large"
    # from "from scratch and small", and it is the only text setup guaranteed to start at chance.
    "bert4_agnews_scratch": Setup("bert_scratch", "AGNEWS", 32, 32, 0.1),
    # Same 66M model and the same hard five-star task, with the transformer blocks reset and only
    # the WordPiece embeddings kept. `distilbert_yelp5` fixed the round-0 accuracy (54% against
    # DBpedia's 99%) but not the plateau: it was done by round 11 and its four windows all landed
    # within 0.7 points of each other, two of them firing on their deadlines rather than on any
    # change in agreement. Resetting the blocks leaves the task genuinely unlearned at round 0.
    # It works: 28.9% at round 0 against 20% chance, 52% by round 7, and agreement falls 0.68 ->
    # 0.28 over twelve rounds where the pretrained run's barely moved. 0.1 is too high - accuracy
    # sits at exactly chance for eight rounds while agreement bounces back up to 0.96.
    "distilbert_fresh_yelp5": Setup("distilbert_fresh", "YELP5", 32, 32, 0.03),
    # The only non-classification setup in the sweep: word-level next-token prediction, where the
    # target is a 128-token sequence rather than one label. Every rate tried diverges and only the
    # round of divergence moves - 0.3 at round 1, 0.1 at 2, 0.03 at 4, 0.01 at 8 - so the ceiling is
    # not the local step but the server one: FedAvgM at 0.9 amplifies it roughly tenfold, which a
    # residual stack absorbs and a recurrent language model does not. Remove it and only then does
    # the rate matter: at beta 0 with clip 0.25 nothing diverges up to lr 40, and the loss after
    # twelve rounds orders exactly as the benchmark's own literature says it should - 5.98 at lr 20,
    # 6.07 at 40, 6.28 at 5, 6.93 at 1, against 7.26 at the 0.1 this used to run at. lr 20 is the
    # standard rate here (Zaremba 2014; PyTorch's word_language_model example) and clipping is what
    # makes it stable, which is why the earlier trials that "diverged" at 1.0 and 5.0 prove nothing:
    # the harness had no clipping then, and beta 0.9 was multiplying every step.
    "lstm_wikitext2": Setup("lstm_lm", "WIKITEXT2", 32, 32, 20.0, server_momentum=0.0),
    "distilbert_sent140": Setup("distilbert", "SENT140", 32, 32, 0.02),
    "distilbert_sent140_nat": Setup("distilbert", "SENT140", 32, 32, 0.02, non_iid=True),
}

HISTORY_ROUNDS: Final[int] = 6
# Fractions of the run's own headroom above chance at which to probe. The last is the run's final
# accuracy, the first is early training, so one setup contributes a whole predictability-vs-stage
# curve rather than a single point.
# Fractions of the decline in client agreement at which to probe. Agreement starts near one, when
# every client is descending the same steep shared gradient, and falls towards zero as that shared
# signal is exhausted and each client is mostly fitting its own data. 0.3 is the volatile early
# phase, 0.5 the stable middle, 0.7 and 0.9 the late phase where client updates diverge.
PHASE_LEVELS: Final[tuple[float, ...]] = (0.3, 0.5, 0.7, 0.9)
# Two targets a round apart would share five of their six history rounds and measure almost the
# same thing; accuracy climbs fast enough early on to produce exactly that without a guard.
MIN_TARGET_SEPARATION: Final[int] = 3
# A diverged run still produces deltas, and they still fit - it just measures the predictability of
# noise. Checked from this round on, against a margin over chance, so it fails instead of reporting.
DIVERGENCE_CHECK_ROUND: Final[int] = 15
DIVERGENCE_MARGIN: Final[float] = 0.05
# Milestones can collide - the first six rounds often already cross 20% and 40% of the headroom,
# and no window can target a round with fewer than six rounds of history behind it.
WINDOWS_PER_SETUP: Final[int] = 4


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", required=True, choices=tuple(SETUPS))
    parser.add_argument("--clients", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--elements", type=int, default=2_000_000)
    parser.add_argument("--lr", type=float, help="Override the calibrated learning rate.")
    parser.add_argument("--server-momentum", type=float,
                        help="Overrides the setup's value; both default to 0.9.")
    parser.add_argument("--grad-clip", type=float,
                        help="Override the setup's local gradient clip norm.")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable random crop/flip and the cosine learning-rate decay.")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-folder", type=Path, default=PROJECT_ROOT / "FL_code/data")
    parser.add_argument("--learning-rates", type=Path, default=RESULTS_DIR / "learning_rates.json")
    parser.add_argument("--out", type=Path, help="CSV to append rows to.")
    parser.add_argument("--n-train", type=int, default=800_000)
    parser.add_argument("--n-test", type=int, default=600_000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--max-iter", type=int, default=1000)
    return parser.parse_args()


def resolve_lr(args: argparse.Namespace, setup: Setup) -> float:
    """Take the override, else the calibrated value, else the setup's fallback."""
    if args.lr is not None:
        return args.lr
    if args.learning_rates.is_file():
        calibrated = json.loads(args.learning_rates.read_text())
        if args.setup in calibrated:
            return float(calibrated[args.setup]["lr"])
    print(f"[{args.setup}] no calibrated lr found; using the built-in fallback {setup.lr}")
    return setup.lr


def normalisation_layer_positions(model: nn.Module, sd_manager: StateDictManager) -> np.ndarray:
    """Flat positions of every parameter belonging to a normalisation layer.

    Excluded from sampling: their per-channel affine parameters are tiny, and their deltas are
    often near-constant. One BERT LayerNorm weight has literally zero spread, which makes the
    codec's `normalization_params` return a scale of zero and trip its own assertion.
    """
    excluded_keys = {
        f"{module_name}.{parameter_name}"
        for module_name, module in model.named_modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm | nn.LayerNorm | nn.GroupNorm)
        for parameter_name, _ in module.named_parameters(recurse=False)
    }
    excluded = np.zeros(sd_manager.param_count, dtype=bool)
    for key, position in zip(sd_manager.keys, sd_manager.get_slices()):
        if key in excluded_keys:
            excluded[position] = True
    return excluded


def slice_normalisation(delta: torch.Tensor, slices: list[slice]) -> np.ndarray:
    """Per-slice (scale, center) from the quantizer's own estimator, as the codec would derive them.

    A slice whose robust scale underflows float16 records a scale of zero; the analysis drops those
    elements rather than dividing by it.
    """
    factors = np.zeros((len(slices), 2), dtype=np.float32)
    for index, position in enumerate(slices):
        try:
            factors[index] = normalization_params(delta[position])
        except AssertionError:
            continue
    return factors


def clone_untrained_state(model: nn.Module, keys: list[str]) -> dict[str, torch.Tensor]:
    """Copy the state entries no client ever transmits, namely BatchNorm running statistics."""
    state = model.state_dict()
    return {key: state[key].detach().cpu().clone() for key in keys}


def load_untrained_state(model: nn.Module, values: dict[str, torch.Tensor]) -> None:
    """Restore one client's private BatchNorm statistics before it trains again."""
    state = model.state_dict()
    with torch.no_grad():
        for key, value in values.items():
            state[key].copy_(value)


def main() -> None:
    """Run one setup's federated training and save its sampled client-delta history."""
    args = _parse_args()
    setup = SETUPS[args.setup]
    output_path = args.out or (RESULTS_DIR / f"history/{args.setup}.npz")

    set_global_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
        # This box pairs an Ampere card with a Turing one, and PyTorch's fused attention raises
        # rather than falling back on Turing, which takes the ViT setup down. Ampere keeps the
        # fast kernel; pre-Ampere drops to the memory-efficient one.
        torch.backends.cuda.enable_flash_sdp(False)

    cfg = FLConfig(
        protocol="identity",
        run_name=args.setup,
        model_name=setup.model_name,
        dataset_name=setup.dataset_name,
        image_size=setup.image_size,
        num_clients=args.clients,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=setup.batch_size,
        lr=resolve_lr(args, setup),
        # An explicit flag beats the setup, so a calibration trial can sweep it.
        server_momentum=next(m for m in (args.server_momentum, setup.server_momentum, 0.9)
                             if m is not None),
        augment=not args.no_augment,
        # Smoothing is a classifier's knob and does not survive the jump to a 33k-token vocabulary:
        # over ten classes it moves 1% of the mass onto each wrong label, over the LM's vocabulary
        # it asks for 0.1 spread across 33,277 of them, lifting every output logit at every token
        # position. The decoder is tied to the embedding, so that pressure lands on the input
        # representation too, and the run walks its loss up past the uniform prior.
        label_smoothing=0.0 if (args.no_augment or setup.dataset_name == "WIKITEXT2") else 0.1,
        # 0.25 is what the WikiText-2 LSTM benchmark ships, but measured here it barely binds: the
        # natural gradient norm over the 85 local steps is 0.164 and only crosses 0.25 in the last
        # quarter, so clipped and unclipped runs match to four decimals. Local training is stable
        # at lr 0.1 either way - a client descends 10.41 -> 10.10 smoothly - and what actually
        # diverges is the server step, which FedAvgM's 0.9 momentum amplifies about tenfold. Kept
        # as a guard on the tail the trace does show growing, not as the fix for divergence.
        grad_clip_norm=(args.grad_clip if args.grad_clip is not None
                        else (0.25 if setup.dataset_name == "WIKITEXT2" else 0.0)),
        non_iid_partition=setup.non_iid,
        seed=args.seed,
        data_folder=args.data_folder,
        # Thirty persistent loaders would hold hundreds of worker processes open at once; the
        # datasets are already preprocessed tensors in shared memory, so collation is a gather.
        num_loader_workers=0,
    )

    # Capped for every group-carrying dataset, IID or not: the natural partition takes one group
    # per client, so its IID twin must draw from exactly the same pool or the two differ in data
    # volume as well as in partition. None elsewhere - there is no pool to cap, and
    # `precompute_dataset_to_shared` rejects the argument rather than ignoring it.
    max_groups = cfg.num_clients if cfg.dataset_name.upper() in GROUP_FIELD else None
    X_train, y_train, groups_train = precompute_dataset_to_shared(
        cfg.dataset_name, cfg.data_folder, "train", torch.float32, None, cfg.seed, cfg.image_size,
        max_groups=max_groups,
    )
    X_test, y_test, _ = precompute_dataset_to_shared(
        cfg.dataset_name, cfg.data_folder, "test", torch.float32, None, cfg.seed, cfg.image_size,
        max_groups=max_groups,
    )
    # Highest label plus one, not the count of distinct labels: a language model's vocabulary has
    # ids that never appear as a target but must still be embeddable, and for every classification
    # set here the labels are contiguous so the two agree.
    cfg.num_classes = int(max(y_train.max(), y_test.max())) + 1

    model = initialize_model(cfg, device)
    sd_manager = StateDictManager(model)
    optimizer = model.configure_optimizer()
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.mixed_precision)

    slices = sd_manager.get_slices()
    eligible = np.flatnonzero(~normalisation_layer_positions(model, sd_manager))
    # Sized from what this setup actually has: ResNet-56 carries 855,770 parameters, fewer than
    # the default 800k train + 600k test rows, so both have to scale down with it.
    elements = min(args.elements, len(eligible))
    args.n_train = min(args.n_train, int(0.6 * elements))
    args.n_test = min(args.n_test, elements - args.n_train)
    if elements < args.elements:
        print(f"[{args.setup}] sampling all {elements:,} usable parameters "
              f"({args.n_train:,} train / {args.n_test:,} test)", flush=True)
    # Anything sampled beyond the train and test rows is carried in the rolling history and in every
    # window snapshot, and then never fitted. Dropping it is statistically free - the rows that
    # remain are the same uniform draw over the parameter vector - and at the default budget it is
    # 30% off four multi-gigabyte buffers.
    args.elements = args.n_train + args.n_test
    assert args.elements <= elements, "the split cannot ask for more rows than were sampled"

    sample_generator = torch.Generator().manual_seed(args.seed)
    chosen = torch.randperm(len(eligible), generator=sample_generator)[: args.elements]
    indices = torch.from_numpy(eligible[chosen.numpy()]).sort().values
    param_of_index = np.searchsorted(np.cumsum(sd_manager.numels), indices.numpy(), side="right")

    test_loader = create_dataloader(X_test, y_test, cfg, device, is_train=False)
    train_loaders = [
        create_dataloader(
            X_train, y_train, cfg, device, is_train=True,
            client_id=client_id, num_clients=cfg.num_clients,
            groups=groups_train,
        )
        for client_id in range(cfg.num_clients)
    ]
    weights = np.array([len(loader.dataset) for loader in train_loaders], dtype=np.float64)
    weights /= weights.sum()

    client_state = {
        client_id: clone_untrained_state(model, sd_manager.non_backprop_state_keys)
        for client_id in range(cfg.num_clients)
    }
    # Only the rounds a window can still reach are kept, so nothing is ever written to disk. A
    # window needs its target plus six rounds of history, and windows fire as training runs.
    history: deque[np.ndarray] = deque(maxlen=HISTORY_ROUNDS + 1)
    factors: deque[np.ndarray] = deque(maxlen=HISTORY_ROUNDS + 1)
    accuracies: list[float] = []
    agreement: list[float] = []
    velocity = torch.zeros(sd_manager.param_count) if cfg.server_momentum > 0 else None

    # Causal window firing. A phase fires when agreement has fallen to (1 - level) of the highest
    # value seen so far - knowable as it happens - or at its deadline if that never occurs, which
    # guarantees every setup contributes all four windows.
    deadlines = [
        HISTORY_ROUNDS + round((index + 1) * (cfg.rounds - HISTORY_ROUNDS) / len(PHASE_LEVELS)) - 1
        for index in range(len(PHASE_LEVELS))
    ]
    pending = list(enumerate(PHASE_LEVELS))
    fired: list[int] = []
    pool = ThreadPoolExecutor(max_workers=1)
    outstanding = None
    split = np.random.default_rng(args.seed).permutation(args.elements)
    train_rows = split[: args.n_train]
    test_rows = split[args.n_train : args.n_train + args.n_test]

    # No default results CSV: without --out this is a calibration or smoke run, and appending it
    # to the sweep's own file mixes throwaway rows into the results. Worse, two concurrent trials
    # both see the file empty and both write a header, and the second one parses back as data.
    csv_path = args.out
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
    # Emptiness, not existence: a run killed before its first window leaves the file created but
    # bare, and skipping the header there makes every later row parse one column out of step.
    csv_new = csv_path is not None and (not csv_path.exists() or csv_path.stat().st_size == 0)
    csv_handle = csv_path.open("a", newline="") if csv_path is not None else None
    writer = csv.DictWriter(csv_handle, fieldnames=FIELDS) if csv_handle is not None else None
    if csv_new:
        writer.writeheader()

    def score_window(stacked, window_factors, common, first, target_round):
        """Fit one window off a snapshot, so training can carry on while this runs.

        The snapshot makes this exact rather than merely concurrent: the fits see the same arrays
        they would have seen inline, so every number is identical to the sequential version.
        """
        for target in target_clients(cfg.num_clients):
            # Each examined client is normalised with its own target vector's factors, exactly as
            # the codec scales side information against the source it is coding.
            sample, usable = normalise(stacked, window_factors[target], param_of_index)
            for row in window_rows(sample, usable, first, target_round, target, cfg.num_clients,
                                   train_rows, test_rows, args.seed, args.max_iter, args.n_jobs):
                if writer is not None:
                    writer.writerow(common | row)
            del sample
        if csv_handle is not None:
            csv_handle.flush()
        return target_round

    print(
        f"[{args.setup}] {cfg.model_name}/{cfg.dataset_name}@{cfg.image_size} on {device}: "
        f"{cfg.num_clients} clients x {len(train_loaders[0].dataset)} samples, {cfg.rounds} rounds, "
        f"{sd_manager.param_count / 1e6:.2f}M params, {cfg.num_classes} classes, lr={cfg.lr}, "
        f"server_momentum={cfg.server_momentum}, augment={cfg.augment}, "
        f"sampling {args.elements} elements",
        flush=True,
    )

    for round_id in range(cfg.rounds):
        started = time.monotonic()
        global_state = sd_manager.clone_trainable(model.state_dict())
        aggregate = torch.zeros(sd_manager.param_count, dtype=torch.float32)
        norm_sum = 0.0
        round_sample = np.zeros((cfg.num_clients, args.elements), dtype=np.float32)
        round_factors = np.zeros((cfg.num_clients, len(slices), 2), dtype=np.float32)

        for client_id in range(cfg.num_clients):
            sd_manager.load_trainable_state(model, global_state)
            load_untrained_state(model, client_state[client_id])
            delta_vec = _train_client_update(
                model, train_loaders[client_id], optimizer, scaler, sd_manager,
                cfg, round_id, client_id,
            )
            assert torch.isfinite(delta_vec).all(), (
                f"Round {round_id}, client {client_id} produced a non-finite delta; lr {cfg.lr} "
                "is probably too high for this setup."
            )
            client_state[client_id] = clone_untrained_state(
                model, sd_manager.non_backprop_state_keys
            )
            round_sample[client_id] = delta_vec[indices].numpy()
            # Derived on the training device: this is ~60 quantile reductions per client-round, and
            # on CPU it is minutes rather than milliseconds.
            round_factors[client_id] = slice_normalisation(delta_vec.to(device), slices)
            aggregate.add_(delta_vec, alpha=float(weights[client_id]))
            norm_sum += float(weights[client_id]) * float(delta_vec.norm())

        history.append(round_sample)
        factors.append(round_factors)
        # How aligned the clients were this round: one when every update points the same way, near
        # zero once they mostly cancel. This is the phase variable the probe windows are placed on.
        agreement.append(float(aggregate.norm()) / norm_sum if norm_sum > 0 else 0.0)

        # FedAvg(M): the deltas are averaged by partition size and applied to the pre-round global
        # model, which the last client's local training left behind. With server momentum the
        # velocity carries across rounds, but nothing client-private does.
        sd_manager.load_trainable_state(model, global_state)
        if velocity is not None:
            velocity.mul_(cfg.server_momentum).add_(aggregate)
            aggregate = velocity
        sd_manager.apply_delta_inplace(model, sd_manager.unflatten(aggregate * cfg.server_lr))

        if cfg.recalibrate_bn:
            recalibrate_batchnorm(model, test_loader, cfg.bn_recalib_batches)
        metrics = evaluate(model, test_loader)
        accuracies.append(float(metrics["acc"]))
        print(
            f"[{args.setup}] round {round_id:03d} done in {time.monotonic() - started:.1f}s - "
            f"{format_metrics(metrics)}, agreement {agreement[-1]:.3f}",
            flush=True,
        )

        chance = 1.0 / cfg.num_classes
        assert not (round_id >= DIVERGENCE_CHECK_ROUND
                    and max(accuracies) < chance + DIVERGENCE_MARGIN * (1.0 - chance)), (
            f"{args.setup} has not cleared chance by round {round_id}: best accuracy "
            f"{max(accuracies):.4f} against a {chance:.4f} chance rate, loss "
            f"{metrics['loss']:.3f}. The run has diverged; lower the learning rate."
        )

        # Fire at most one window per round, once the buffer holds a full history.
        if len(history) < HISTORY_ROUNDS + 1 or not pending:
            continue
        if fired and round_id - fired[-1] < MIN_TARGET_SEPARATION:
            continue
        peak = max(agreement)
        index, level = pending[0]
        if not (agreement[-1] <= (1.0 - level) * peak or round_id >= deadlines[index]):
            continue

        pending.pop(0)
        fired.append(round_id)
        first = round_id - HISTORY_ROUNDS
        reason = "phase" if agreement[-1] <= (1.0 - level) * peak else "deadline"
        common = {
            "setup": args.setup, "target_accuracy": round(accuracies[round_id], 5),
            # How aligned the clients were at this window: the phase variable, not an accuracy.
            "agreement": round(agreement[round_id], 5),
            "best_accuracy_so_far": round(max(accuracies), 5),
        }
        # One outstanding window at a time: the snapshot is ~1.7 GB, and a second in flight would
        # buy nothing since the worker is already saturating its share of the cores.
        if outstanding is not None:
            outstanding.result()
        outstanding = pool.submit(
            score_window, np.stack(history), factors[-1].copy(), common, first, round_id)
        print(
            f"[{args.setup}] window {first}-{round_id - 1}->{round_id} fired on {reason} "
            f"(level {level:.0%}, agreement {agreement[-1]:.3f} of peak {peak:.3f}, "
            f"acc {accuracies[round_id]:.3f}); fitting alongside training",
            flush=True,
        )

    if outstanding is not None:
        outstanding.result()
    pool.shutdown()
    if csv_handle is not None:
        csv_handle.close()
    unfired = [f"{level:.0%}" for _, level in pending]
    print(
        f"[{args.setup}] done: final accuracy {max(accuracies):.4f}, agreement "
        f"{agreement[0]:.3f} -> {agreement[-1]:.3f}, windows fired at rounds {fired}"
        + (f"; never fired: {unfired}" if unfired else ""),
        flush=True,
    )


if __name__ == "__main__":
    main()
