"""Recompute archived evidence or report complete matched history-value windows as text tables."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from Experiments.Protocol_test.rd_metrics import mean_wmape_db, rd_curve_gap
from Experiments.Protocol_test.records import read_completed_case


def arrays(rows: pd.DataFrame, field: str) -> NDArray[np.float64]:
    """Read a measured per-stage field without substituting another rate source."""
    values = np.stack(rows[field].map(ast.literal_eval)).astype(np.float64)
    assert np.isfinite(values).all(), f"Non-finite {field} in {rows.method.unique()}."
    return values


def curve(rows: pd.DataFrame) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Average cumulative rates and raw WMAPE before converting distortion to dB."""
    return arrays(rows, "rate_stages").cumsum(axis=1).mean(axis=0), mean_wmape_db(arrays(rows, "stage_wmapes"))


def table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a full square or stage table without depending on an optional Markdown package."""
    return "\n".join("| " + " | ".join(row) + " |" for row in (headers, ["---"] * len(headers), *rows))


def measurements(roots: list[Path]) -> pd.DataFrame:
    """Load all declared completed cases, requiring one common trace and matched populations."""
    frames: list[pd.DataFrame] = []
    traces: list[dict[str, object]] = []
    for root in roots:
        manifest = json.loads((root / "test_config.json").read_text())["identity"]
        traces.append(manifest["trace"])
        for case in manifest["cases"]:
            assert case["codec_id"] in {"All", "Own"}, f"Unknown history-value method in {root}: {case['codec_id']}."
            path = root / "cases" / case["codec_id"] / case["case_id"]
            identity = json.loads((path / "complete.json").read_text())["identity"]
            assert identity["trace"] == manifest["trace"], f"Case/experiment trace mismatch: {path}."
            assert identity["protocol_snapshot"]["history_value_semantics"] == 1, f"Different history policy: {path}."
            frame = read_completed_case(path)
            frame["seed"] = identity["seed"]
            fields = {"All/full": "oracle_full_si_rans_stage_rates"} if case["codec_id"] == "All" else {
                "Own/full": "oracle_full_si_rans_stage_rates", "Own/own": "temporal_si_rans_stage_rates"}
            for method, field in fields.items():
                frames.append(frame.assign(method=method, rate_stages=frame[field]))
    assert all(trace == traces[0] for trace in traces), "Cannot pool different FL traces or trace devices."
    result = pd.concat(frames, ignore_index=True)
    keys = ["seed", "start_round", "round_id", "client_id"]
    groups = [group for _, group in result.groupby("method", sort=False)]
    assert all(not group.duplicated(keys).any() for group in groups), "Duplicate seed/window observations."
    assert all(set(group[keys].itertuples(index=False, name=None)) ==
               set(groups[0][keys].itertuples(index=False, name=None)) for group in groups), "Unmatched method coverage."
    return result


def archived_measurements(root: Path) -> pd.DataFrame:
    """Read the two retained 45-row historical windows as prior estimates, never as rANS."""
    frames: list[pd.DataFrame] = []
    expected = [(round_id, client) for round_id in range(12, 21) for client in range(5)]
    for method, name in (("O/full-prior", "run5_longf_o_elem"), ("T/full-prior", "run7_longf_t_elem")):
        frame = pd.read_csv(root / name / "compression_records.csv")
        assert list(frame[["round_id", "client_id"]].itertuples(index=False, name=None)) == expected
        frames.append(frame.assign(method=method, rate_stages=frame.prior_stage_rates,
            oracle_full_si_prior_stage_rates=frame.prior_stage_rates, start_round=12, seed=43))
    return pd.concat(frames, ignore_index=True)


def report(frame: pd.DataFrame) -> str:
    """Print pooled/per-start matrices, whole-window exclusions and cumulative stage measurements."""
    methods = list(frame.method.unique())
    flags: set[tuple[int, int, int]] = set()
    reasons: list[str] = []
    for method, rows in frame.groupby("method", sort=False):
        rates, distortion = arrays(rows, "rate_stages"), arrays(rows, "stage_wmapes")
        bad_rate = (rates > np.log2(rows.bins_per_plane.to_numpy()[:, None]) + .05).any(axis=1)
        dead = (rates < 1e-6).any(axis=1) | (np.diff(distortion, axis=1) >= 0).any(axis=1)
        errors = rows.symbol_error_rate.fillna(0).gt(0).to_numpy() if "symbol_error_rate" in rows else np.zeros(len(rows), dtype=bool)
        for (_, row), rate, stage, error in zip(rows.iterrows(), bad_rate, dead, errors, strict=True):
            if rate or stage or error:
                key = (int(row.seed), int(row.start_round), int(row.client_id))
                flags.add(key)
                reasons.append(f"{method}: seed/start/client {key}, round {row.round_id}: " +
                    ", ".join(label for label, flag in (("rate > log2(bins)+0.05", rate), ("dead/non-improving stage", stage), ("symbol error", error)) if flag))
    lines = ["Rates: bits/float; row versus column (%), negative favors row. All stages are cumulative.",
        ("Full-SI rANS is primary. Own/own is the separate native-temporal transport comparison."
         if "oracle_full_si_rans_stage_rates" in frame else
         "Historical estimated full-server-SI prior rates ONLY; no measured rANS or symbol-error fields survive. Window is one trained + EIGHT frozen rounds (not the default ten-round window)."),
        f"Codec seeds: {sorted(map(int, frame.seed.unique()))}; starts: {sorted(map(int, frame.start_round.unique()))}.",
        "Exclusion sensitivity removes the union of flagged seed/start/clients from every method for the entire window.",
        *reasons, f"Flagged whole-window clients: {len(flags)}."]
    scopes = [("Pooled", frame), *((f"Start {start}", rows) for start, rows in frame.groupby("start_round"))]
    if frame.seed.nunique() > 1:
        scopes += [(f"Codec seed {seed}", rows) for seed, rows in frame.groupby("seed")]
    for scope, subset in scopes:
        for exclusion in (False, True):
            selected = subset.loc[[not exclusion or (row.seed, row.start_round, row.client_id) not in flags
                                   for row in subset.itertuples()]]
            lines += [f"\n{scope}; {'symmetric exclusions' if exclusion else 'all clients'}; " +
                f"retained {len(selected) // len(methods)}/{len(subset) // len(methods)} matched client-rounds per method."]
            if selected.empty:
                lines.append("— (no retained observations)")
                continue
            curves = {method: curve(rows) for method, rows in selected.groupby("method", sort=False)}
            usable = {method: bool((np.diff(rate) > 0).all() and (np.diff(db) < 0).all())
                      for method, (rate, db) in curves.items()}
            lines.append(table(["Row / column", *methods], [[method, *[
                (f'{rd_curve_gap(*curves[method], *curves[reference])["rate_gap_percent"]:+.3f}'
                 if usable[method] and usable[reference] else "—") if method != reference else "0.000"
                for reference in methods]] for method in methods]))
            if scope.startswith("Codec seed") or (exclusion and not flags):
                continue
            for phase, rows in [("Overall", selected), ("Trained diagnostic", selected[selected.round_id.eq(selected.start_round)]),
                                ("Frozen diagnostic", selected[selected.round_id.ne(selected.start_round)])]:
                points: list[list[str]] = []
                for method, group in rows.groupby("method", sort=False):
                    rates, db = curve(group)
                    wmape = arrays(group, "stage_wmapes").mean(axis=0)
                    stage_fields = ("quantizer_prior_stage_rates", "oracle_full_si_prior_stage_rates",
                        "coder_stage_rates", "temporal_si_rans_stage_rates", "oracle_full_si_rans_stage_rates")
                    staged = {field: arrays(group, field).cumsum(axis=1).mean(axis=0)
                              for field in stage_fields if field in group and group[field].notna().all()}
                    for stage in range(len(rates)):
                        scalars = [f"{group[field].mean():.6f}" if stage == len(rates) - 1 and field in group and group[field].notna().all() else "—"
                                   for field in ("marginal_rate", "temporal_si_prior_rate", "server_si_prior_rate")]
                        points.append([method, str(stage + 1), scalars[0],
                            f'{staged["quantizer_prior_stage_rates"][stage]:.6f}' if "quantizer_prior_stage_rates" in staged else "—",
                            *scalars[1:], *[f"{staged[field][stage]:.6f}" if field in staged else "—" for field in stage_fields[1:]],
                            f"{rates[stage]:.6f}", f"{db[stage]:.3f} ({wmape[stage]:.3f}%)"])
                lines += [f"\n{phase}", table(["Method", "Stage", "Marginal total", "Joint prior", "Temporal prior total", "Native full-SI prior total",
                    "Oracle prior", "Selected rANS", "Temporal rANS", "Oracle full-SI rANS", "Comparison rate", "WMAPE dB (raw %)"], points)]
    for method, rows in frame.groupby("method", sort=False):
        errors = str(rows.symbol_error_rate.max()) if "symbol_error_rate" in rows and rows.symbol_error_rate.notna().all() else "— (unmeasured)"
        overhead = str(rows.oracle_full_si_rans_overhead_rate.mean()) if "oracle_full_si_rans_overhead_rate" in rows else "— (unmeasured)"
        lines.append(f"{method}: max symbol error rate {errors}; mean included oracle rANS overhead {overhead} bits/float.")
    return "\n\n".join(lines).replace("nan", "—") + "\n"


def main() -> None:
    """Report complete experiment roots, or independently recompute the archived O/T windows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="*")
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.archive:
        root = Path(__file__).resolve().parents[1] / "Archive_final_experiment_reports/2026-08_cross_worker_side_information/results/records"
        frame = archived_measurements(root)
    else:
        assert args.roots, "Provide completed history-value output roots, or --archive."
        frame = measurements(args.roots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report(frame))


if __name__ == "__main__":
    main()
