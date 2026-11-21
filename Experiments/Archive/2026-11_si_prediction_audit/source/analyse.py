"""How much of a client's next-round delta is recoverable from decoder-side history?

For one element of one client's update, the decoder may hold: that client's own past rounds, the
other clients' past rounds, and - because clients are decoded in rank order - the other clients'
*current* round for every rank below it. This fits a boosting tree per element on exactly those
columns and ablates the side information from thirty clients down to one, so the curve separates
what own history buys from what cross-client history adds.

Each setup is probed at several points along its own training curve - `run.py` picks the windows by
measured test accuracy and records them in the archive - so predictability can be read against
training stage rather than confounded with it.

Reads the sampled histories written by `run.py` and appends one CSV row per fit, so the output is
readable while the sweep runs and a restart skips work already done.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterator
from pathlib import Path
import sys
import time
from typing import Final

import numpy as np
from numpy.typing import NDArray
import torch
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from FL_code.cancer_protocol.wz_quantizer import (  # noqa: E402
    TRAINING_DEDUPLICATION_MIN_FRACTION,
    float_prefix,
    unique_row_groups,
)

# The quantizer's own training default.
TRAINING_MATCH_BITS: Final[int] = 26
# A leaf must carry this much summed weight. LightGBM measures leaf size by hessian, which for
# squared loss is the sample weight, so collapsing duplicate rows into one weighted row leaves the
# constraint - and the fitted model - unchanged. sklearn's HistGradientBoosting counts rows instead,
# which made the same dedup shift the reported MSE ratio by 10%.
MIN_LEAF_WEIGHT: Final[float] = 50.0

EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENT_DIR.parent / "results"

# Spaced across the decode order, so each sees a different amount of same-round side information.
# Client 0 is excluded because nothing is decoded before it.
TARGET_CLIENTS: Final[tuple[int, ...]] = (5, 17, 29)


def target_clients(num_clients: int) -> tuple[int, ...]:
    """TARGET_CLIENTS restricted to clients that exist, so smoke runs with few clients still fit."""
    assert num_clients >= 2, f"Need at least two clients to have a decode order; got {num_clients}."
    return tuple(c for c in TARGET_CLIENTS if c < num_clients) or (num_clients - 1,)
# Side-information set sizes; the target client is always retained, so 1 is own-history-only.
LEVELS: Final[tuple[int, ...]] = (30, 10, 5, 1)

FIELDS: Final[tuple[str, ...]] = (
    "setup", "window", "target_round", "target_accuracy", "agreement", "best_accuracy_so_far",
    "target_client", "model", "level_k", "n_si_clients", "n_features", "n_same_round_cols",
    "n_train", "n_test", "r2", "mse", "var_y", "pearson", "bits_gain", "fit_seconds",
)


def si_clients(target: int, n_clients: int, level: int, seed: int) -> list[int]:
    """Pick the `level` clients whose history the decoder may use, always including the target.

    The other clients come from one permutation seeded per target, truncated, so the levels are
    nested subsets and a smaller level never sees a client a larger level did not.
    """
    others = np.array([j for j in range(n_clients) if j != target])
    order = np.random.default_rng(seed + target).permutation(others)
    return sorted([target, *order[: level - 1].tolist()])


def build_features(
    sample: NDArray[np.float32],
    row_of_round: dict[int, int],
    window_rounds: range,
    target_round: int,
    target: int,
    si: list[int],
    rows: NDArray[np.int64] | None = None,
) -> tuple[NDArray[np.float32], int]:
    """Stack the decoder-available columns for one (target client, round, side-information set).

    `rows` restricts the build to the elements actually fitted or scored; materialising all of them
    and slicing afterwards wastes a third of a 1.7 GB allocation per level.
    """
    take = (lambda column: column) if rows is None else (lambda column: column[rows])
    columns = [take(sample[row_of_round[r], target]) for r in window_rounds]
    for client in si:
        if client != target:
            columns.extend(take(sample[row_of_round[r], client]) for r in window_rounds)
    # Same-round side information: clients decoded before the target are already reconstructed.
    same_round = [client for client in si if client < target]
    columns.extend(take(sample[row_of_round[target_round], client]) for client in same_round)
    return np.stack(columns, axis=1), len(same_round)


def normalise(
    sample: NDArray[np.float32],
    factors: NDArray[np.float32],
    param_of_index: NDArray[np.int64],
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Apply the target vector's per-slice (scale, center) to the target and to every SI vector.

    This is what `normalize_side_info_tensor` does: side information is scaled by the *source's*
    factors rather than its own, which is legitimate because those factors travel to the decoder as
    float16 metadata, and it is what keeps SI and target on one scale. Elements whose slice has a
    scale of zero - the estimator underflowed float16 - are reported as unusable.
    """
    scale = factors[param_of_index, 0]
    center = factors[param_of_index, 1]
    usable = scale != 0
    return ((sample - center) / np.where(usable, scale, 1.0)).astype(np.float32), usable


def deduplicate(features: NDArray[np.float32], target: NDArray[np.float32]) -> tuple[
    NDArray[np.float32], NDArray[np.float32], NDArray[np.float64] | None
]:
    """Collapse rows agreeing on every feature, weighting each survivor by its group size.

    Exact for squared loss: within a group of identical inputs, sum (y_i - f(x))^2 is
    n * (mean(y) - f(x))^2 plus a constant, so fitting the group mean with weight n gives the same
    model as fitting every row. Uses the quantizer's own row grouping, above its own engagement
    gate. Normalisation has to come first - on raw deltas the duplicate fraction is under 1%, after
    normalisation it is 24-56%.
    """
    keys = float_prefix(torch.from_numpy(np.ascontiguousarray(features)), TRAINING_MATCH_BITS)
    groups = unique_row_groups((keys,), 32)[1].numpy()
    unique_count = int(groups.max()) + 1
    if 1 - unique_count / len(groups) < TRAINING_DEDUPLICATION_MIN_FRACTION:
        return features, target, np.ones(len(target), dtype=np.float64)

    counts = np.bincount(groups, minlength=unique_count).astype(np.float64)
    first = np.zeros(unique_count, dtype=np.int64)
    first[groups[::-1]] = np.arange(len(groups))[::-1]
    summed = np.bincount(groups, weights=target.astype(np.float64), minlength=unique_count)
    return features[first], (summed / counts).astype(np.float32), counts


def score(y_true: NDArray[np.float32], y_pred: NDArray[np.float32]) -> dict[str, float]:
    """Prediction quality, including the rate-equivalent bits a perfect coder would save."""
    mse = float(np.mean((y_true - y_pred) ** 2))
    var = float(np.var(y_true))
    spread = float(np.std(y_pred))
    return {
        "mse": mse,
        "var_y": var,
        "r2": 1.0 - mse / var,
        "pearson": float(np.corrcoef(y_true, y_pred)[0, 1]) if spread > 0 else float("nan"),
        "bits_gain": 0.5 * float(np.log2(var / mse)) if mse > 0 else float("inf"),
    }


def window_rows(
    sample: NDArray[np.float32],
    usable: NDArray[np.bool_],
    first: int,
    target_round: int,
    target: int,
    n_clients: int,
    train: NDArray[np.int64],
    test: NDArray[np.int64],
    seed: int = 43,
    max_iter: int = 1000,
    n_jobs: int = -1,
) -> Iterator[dict[str, object]]:
    """Fit every (examined client, side-information level) for one already-normalised window.

    One examined client, because `sample` must already be normalised with *that* client's factors.
    `sample` is indexed [round - first, client, element]. Called straight from the training loop,
    so a window is scored from the rolling buffer and never written to disk.
    """
    row_of = {r: i for i, r in enumerate(range(first, target_round + 1))}
    window_rounds = range(first, target_round)
    keep_train, keep_test = train[usable[train]], test[usable[test]]

    y = sample[row_of[target_round], target]
    shared: dict[str, object] = {
        "window": f"{first}-{target_round - 1}", "target_round": target_round,
        "target_client": target, "n_train": len(keep_train), "n_test": len(keep_test),
    }
    for model, prediction in (
        ("baseline_zero", np.zeros_like(y[keep_test])),
        ("baseline_persistence", sample[row_of[target_round - 1], target][keep_test]),
    ):
        yield shared | {"model": model, "level_k": 0, "n_si_clients": 0, "n_features": 0,
                        "n_same_round_cols": 0, "fit_seconds": 0.0} | score(
                            y[keep_test], prediction)

    for level in LEVELS:
        si = si_clients(target, n_clients, level, seed)
        X, n_same_round = build_features(sample, row_of, window_rounds, target_round, target, si)
        started = time.monotonic()
        fit_X, fit_y, weight = deduplicate(X[keep_train], y[keep_train])
        cut = int(0.9 * len(fit_y))
        scale = float(np.std(fit_y))
        regressor = LGBMRegressor(
            n_estimators=max_iter, learning_rate=0.03, num_leaves=63, min_child_samples=1,
            min_sum_hessian_in_leaf=MIN_LEAF_WEIGHT, random_state=seed, n_jobs=n_jobs,
            verbose=-1,
        ).fit(
            fit_X[:cut], fit_y[:cut] / scale, sample_weight=weight[:cut],
            eval_X=fit_X[cut:], eval_y=fit_y[cut:] / scale,
            eval_sample_weight=[weight[cut:]],
            callbacks=[early_stopping(40, verbose=False), log_evaluation(0)],
        )
        metrics = score(y[keep_test], regressor.predict(X[keep_test]) * scale)
        yield shared | {"model": f"hgb_k{level}", "level_k": level, "n_si_clients": len(si),
                        "n_features": X.shape[1], "n_same_round_cols": n_same_round,
                        "fit_seconds": round(time.monotonic() - started, 1)} | metrics
        del X, fit_X


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-dir", type=Path, default=RESULTS_DIR / "history")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "predictability.csv")
    parser.add_argument("--setups", nargs="*", help="Restrict to these setup names.")
    parser.add_argument("--n-train", type=int, default=800_000)
    parser.add_argument("--n-test", type=int, default=600_000)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="LightGBM threads; halve it when two queues run at once.")
    parser.add_argument("--seed", type=int, default=43)
    return parser.parse_args()


def main() -> None:
    """Sweep every setup, window, target client and side-information level, appending CSV rows."""
    args = _parse_args()
    paths = sorted(args.history_dir.glob("*.npz"))
    if args.setups:
        paths = [path for path in paths if path.stem in args.setups]
    assert paths, f"No history archives found in {args.history_dir}."

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, ...]] = set()
    if args.out.exists():
        with args.out.open(newline="") as handle:
            done = {
                (row["setup"], row["target_round"], row["target_client"], row["model"])
                for row in csv.DictReader(handle)
            }
    handle = args.out.open("a", newline="")
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    if not done:
        writer.writeheader()

    for path in paths:
        setup = path.stem
        archive = np.load(path)
        n_clients = int(archive["clients"])
        row_of_round = {int(r): row for row, r in enumerate(archive["kept_rounds"])}
        accuracies = archive["accuracies"]
        chance = 1.0 / int(archive["num_classes"])
        final_accuracy = float(accuracies.max())
        headroom = final_accuracy - chance

        # No permuted copy: at three million elements that would double a ~11 GB array. The rows
        # are split by index instead, and rows are weighted towards test because the instability
        # this round exists to fix lives in the MSE estimate, not in the fit.
        raw_history = archive["history"]
        all_factors = archive["norm_factors"]
        param_of_index = archive["param_of_index"]
        order = np.random.default_rng(args.seed).permutation(raw_history.shape[2])
        train, test = order[: args.n_train], order[args.n_train : args.n_train + args.n_test]

        for first, target_round in archive["windows"].tolist():
            window_rounds = range(first, target_round)
            target_accuracy = float(accuracies[target_round])
            for target in target_clients(raw_history.shape[1]):
                # Normalise the whole window with the target vector's factors, exactly as the
                # codec normalises its side information against the source it is coding.
                sample, usable = normalise(
                    raw_history[[row_of_round[r] for r in range(first, target_round + 1)]],
                    all_factors[row_of_round[target_round], target],
                    param_of_index,
                )
                row_of_round_window = {r: i for i, r in enumerate(range(first, target_round + 1))}
                keep_train = train[usable[train]]
                keep_test = test[usable[test]]
                y = sample[row_of_round_window[target_round], target]
                shared = {
                    "setup": setup, "window": f"{first}-{target_round - 1}",
                    "target_round": target_round, "target_accuracy": round(target_accuracy, 5),
                    # Where this window sits on the run's own trajectory: 0 is chance, 1 is the
                    # best accuracy the run reached. Comparable across setups with different ceilings.
                    "accuracy_frac": round((target_accuracy - chance) / headroom, 4),
                    "final_accuracy": round(final_accuracy, 5),
                    "target_client": target,
                    "n_train": len(keep_train), "n_test": len(keep_test),
                }

                for model, prediction in (
                    ("baseline_zero", np.zeros_like(y[keep_test])),
                    ("baseline_persistence", sample[row_of_round_window[target_round - 1], target][keep_test]),
                ):
                    if (setup, str(target_round), str(target), model) in done:
                        continue
                    writer.writerow(
                        shared | {"model": model, "level_k": 0, "n_si_clients": 0,
                                  "n_features": 0, "n_same_round_cols": 0, "fit_seconds": 0.0}
                        | score(y[keep_test], prediction)
                    )
                    handle.flush()

                for level in LEVELS:
                    model = f"hgb_k{level}"
                    if (setup, str(target_round), str(target), model) in done:
                        continue
                    si = si_clients(target, n_clients, level, args.seed)
                    X, n_same_round = build_features(
                        sample, row_of_round_window, window_rounds, target_round, target, si
                    )
                    started = time.monotonic()
                    # Test rows are never collapsed: the reported MSE must stay the one every
                    # element would have given.
                    fit_X, fit_y, weight = deduplicate(X[keep_train], y[keep_train])
                    cut = int(0.9 * len(fit_y))
                    # Deltas are tiny, so the regressor's absolute `tol` would read every real
                    # improvement as noise and stop after ten iterations; fitting a unit-variance
                    # target lets early stopping find each configuration's own optimum, which
                    # matters because six features converge far sooner than two hundred.
                    scale = float(np.std(fit_y))
                    regressor = LGBMRegressor(
                        n_estimators=args.max_iter, learning_rate=0.03, num_leaves=63,
                        min_child_samples=1, min_sum_hessian_in_leaf=MIN_LEAF_WEIGHT,
                        random_state=args.seed, n_jobs=args.n_jobs, verbose=-1,
                    ).fit(
                        fit_X[:cut], fit_y[:cut] / scale, sample_weight=weight[:cut],
                        eval_X=fit_X[cut:], eval_y=fit_y[cut:] / scale,
                        eval_sample_weight=[weight[cut:]],
                        callbacks=[early_stopping(40, verbose=False), log_evaluation(0)],
                    )
                    metrics = score(y[keep_test], regressor.predict(X[split_at:]) * scale)
                    writer.writerow(
                        shared | {"model": model, "level_k": level, "n_si_clients": len(si),
                                  "n_features": X.shape[1], "n_same_round_cols": n_same_round,
                                  "fit_seconds": round(time.monotonic() - started, 1)}
                        | metrics
                    )
                    handle.flush()
                    print(
                        f"{setup} r{target_round}(acc {target_accuracy:.3f}) c{target} "
                        f"k={level:2d} ({X.shape[1]:3d} feats, {len(fit_y):,}/{len(keep_train):,} rows, "
                        f"{time.monotonic() - started:5.1f}s): "
                        f"r2={metrics['r2']:.4f} bits={metrics['bits_gain']:.3f}",
                        flush=True,
                    )
                    del X, fit_X

        del raw_history
    handle.close()
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
