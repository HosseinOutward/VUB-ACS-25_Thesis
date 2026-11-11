"""Run matched S-codec measurements on the shared thirty-client trace."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from itertools import permutations
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from typing import Any

import torch

from Experiments.Protocol_test import records
from FL_code.FL_core.codec import create_protocol, simulate_compression
from FL_code.FL_core.explicit_cache import atomic_output
from FL_code.FL_core.utils import parse_configurable_name, set_global_seed
from FL_code.cancer_protocol.cancer_protocol import _WZProtocol
from FL_code.cancer_protocol.round_codecs import _WZRoundCodec
from FL_code.cancer_protocol.sampled_codec import SampledRoundCodec

from .config import RunPlan, codec_seed, load_run_plan, source_fingerprint
from .checkpoints import load_codec
from .load import LoadedSetup, decode_frozen_o, load_setup
from .encoder_history import RawEncoderHistory
from .warm_protocol import _CheckpointProtocol


_REPO_ROOT = Path(__file__).resolve().parents[2]
_PROTOCOL = "wz_cancer"
_START_ROUND = 10
_WINDOW_ROUNDS = 10
_NUM_CLIENTS = 30
_INITIAL_SI = "decoded_O_F_history"
_CODEC_SEED_POLICY = "codec_seed(seed,round_id,client_id)"
_SERIAL_SCHEDULER_POLICY = "seed_major_then_codec_label_serial_subprocesses"
_PARALLEL_SCHEDULER_POLICY = "paired_subprocesses_memavailable_gate_serial_fallback"


def _scheduled_cases(plan: RunPlan) -> tuple[tuple[tuple[str, int], ...], ...]:
    """Group configured codec pairs at their first encountered label and seed."""
    groups = {label: group for group in plan.parallel_groups for label in group}
    scheduled: list[tuple[tuple[str, int], ...]] = []
    scheduled_labels: set[tuple[str, int]] = set()
    for label, seed in plan.cases:
        if (label, seed) in scheduled_labels:
            continue
        group = groups.get(label)
        if group is None:
            scheduled.append(((label, seed),))
            scheduled_labels.add((label, seed))
            continue
        partner = next(member for member in group if member != label)
        scheduled.append(((label, seed), (partner, seed)))
        scheduled_labels.update(((label, seed), (partner, seed)))
    return tuple(scheduled)


def _available_memory_mib() -> int:
    """Read Linux's current available memory for a conservative two-worker gate."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("/proc/meminfo does not contain MemAvailable.")


def _case_metadata(plan: RunPlan, label: str) -> dict[str, Any]:
    """Return the records contract for one measured codec window."""
    token = plan.codecs[label]
    assert token and token != "F", f"Codec {label!r} must train a non-F round at round {_START_ROUND}."
    return {
        "protocol": _PROTOCOL,
        "start_round": _START_ROUND,
        "initial_si": _INITIAL_SI,
        "client_ids": list(plan.client_ids),
        "round_codecs": [token, *(["F"] * (_WINDOW_ROUNDS - 1))],
    }


def _experiment_identity(
    plan: RunPlan, trace_identity: dict[str, Any], setup_identity: dict[str, Any],
) -> dict[str, Any]:
    """Build the experiment identity shared by the manifest and all cases."""
    labels = tuple(plan.codecs)
    snapshots: dict[str, Any] = {}
    for label, token in plan.codecs.items():
        protocol = _CheckpointProtocol()
        protocol.set_schedule(_START_ROUND, (token,) + ("F",) * 9)
        snapshots[label] = json.loads(json.dumps(protocol.config_snapshot()))
    return {
        "name": plan.name,
        "trace": trace_identity,
        "setup": setup_identity,
        "codec_seed_policy": _CODEC_SEED_POLICY,
        "case_scheduling": _PARALLEL_SCHEDULER_POLICY if plan.parallel_groups else _SERIAL_SCHEDULER_POLICY,
        "parallel_groups": [list(group) for group in plan.parallel_groups],
        "parallel_worker_memory_mib": plan.parallel_worker_memory_mib,
        "protocol_snapshots": snapshots,
        "assumptions": {
            "global_trajectory": "raw_updates_independent_of_quantization",
            "population": list(range(_NUM_CLIENTS)),
            "client_order": "ascending_with_earlier_clients_current_round_visible",
            "bootstrap_history": "decoded_O_F_rounds_5_through_9",
            "bootstrap_worker_feedback": "own_decoded_updates_granted_before_measurement_unaccounted_setup_cost",
            "unmeasured_clients": "original_four_plane_O_weights_frozen",
            "unmeasured_metrics": "omitted_reconstruction_only",
            "frozen_prior_refit": False,
            "native_prior_heldout_proxy": "checkpoint_selection_only_not_oracle_transport_rate",
            "quantizer_initialization": "own_client_preceding_deployed_checkpoint",
            "t_initialization": "separate_T_setup_checkpoints_encoder_history_zero_column_pad",
            "encoder_history": "K_same_client_strictly_prior_O_raw_train_inference_S_reconstructed_train_raw_inference_T_reconstructed_train_inference_no_history_transmission",
            "encoder_history_warm_projection": "preserve_scalar_encoder_column_and_zero_pad_added_columns",
        },
        "cases": [
            {
                "codec_id": label,
                "case_id": f"seed{seed}",
                **_case_metadata(plan, label),
            }
            for label, seed in plan.cases
        ],
        "comparisons": [list(pair) for pair in permutations(labels, 2)],
    }


def _complete_identity(
    experiment_identity: dict[str, Any], plan: RunPlan, label: str, seed: int,
) -> dict[str, Any]:
    """Build the exact reuse identity for one codec/seed case."""
    return {
        "trace": experiment_identity["trace"],
        "setup": experiment_identity["setup"],
        "codec_seed_policy": experiment_identity["codec_seed_policy"],
        "protocol_snapshot": experiment_identity["protocol_snapshots"][label],
        "assumptions": experiment_identity["assumptions"],
        "case": _case_metadata(plan, label),
        "seed": seed,
    }


def _case_dir(plan: RunPlan, label: str, seed: int) -> Path:
    """Return one case's measured output directory."""
    return plan.output_root / "cases" / label / f"seed{seed}"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically publish one JSON artifact."""
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False))


def _setup_identity(plan: RunPlan) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read small setup metadata; only the case workers reconstruct decoder objects."""
    manifest = json.loads((plan.setup_root / "manifest.json").read_text())
    assert manifest["num_clients"] == _NUM_CLIENTS
    if torch.device(plan.fit_device).type == "cuda":
        torch.cuda.set_device(torch.device(plan.fit_device))
    setup_identity = {"manifest": manifest, "source_fingerprint": source_fingerprint()}
    if plan.t_setup_root is not None:
        setup_identity["t_manifest"] = json.loads((plan.t_setup_root / "manifest.json").read_text())
    return manifest["trace"], setup_identity


def _prepare_output(plan: RunPlan, plan_path: Path) -> dict[str, Any]:
    """Create or validate the experiment manifest before any case subprocess starts."""
    trace_identity, setup_identity = _setup_identity(plan)
    identity = _experiment_identity(plan, trace_identity, setup_identity)
    manifest_path = plan.output_root / "test_config.json"
    if manifest_path.exists():
        stored = json.loads(manifest_path.read_text())
        mismatched = records.identity_mismatches(identity, stored["identity"])
        assert not mismatched, f"Experiment identity differs at {manifest_path}: {mismatched}."
        return identity

    if plan.output_root.exists():
        assert plan.output_root.is_dir(), f"Output root is not a directory: {plan.output_root}."
        assert not any(plan.output_root.iterdir()), (
            f"Output root has results but no test_config.json: {plan.output_root}."
        )
    plan.output_root.mkdir(parents=True, exist_ok=True)
    provenance = {
        "plan_path": str(plan_path),
        "output_root": str(plan.output_root),
        "source_fingerprint": identity["setup"]["source_fingerprint"],
        "plan": plan.model_dump(mode="json"),
    }
    _write_json(plan.output_root / "test_config.json", {
        "identity": identity,
        "provenance": provenance,
    })
    return identity


def _transplant_setup_state(target: _WZProtocol, source: _WZProtocol) -> None:
    """Install the loaded decoder ledgers and per-client O codecs on a fresh schedule."""
    target._recons_history = source._recons_history
    target.histories = source.histories
    target.last_trained_codec = dict(source.last_trained_codec)
    target.refit_priors_on_frozen = source.refit_priors_on_frozen


def _case_protocols(setup: LoadedSetup, token: str) -> tuple[_WZProtocol, _WZProtocol]:
    """Create measured and frozen protocol views over the same loaded decoder state."""
    schedule = (token, *(["F"] * (_WINDOW_ROUNDS - 1)))
    measured = _CheckpointProtocol(sd_slices=setup.manager.get_slices())
    assert isinstance(measured, _WZProtocol), "S-codec setup must use a WZ protocol."
    measured.set_schedule(_START_ROUND, schedule)
    _transplant_setup_state(measured, setup.protocol)
    measured.parents = setup.parents
    measured.raw_history = setup.raw_history

    frozen = create_protocol(setup.protocol.protocol_name_full, setup.manager.get_slices())
    assert isinstance(frozen, _WZProtocol), "S-codec setup must use a WZ protocol."
    frozen.set_schedule(_START_ROUND, schedule)
    _transplant_setup_state(frozen, setup.protocol)
    # BaseProtocol rejects a schedule beginning with F because ordinary callers have no prior
    # codec. The setup has an O codec for every client, so this view is valid for the unmeasured
    # clients and never invokes the placeholder training token.
    frozen.warmup_round_codecs = ("I",) * _START_ROUND + ("F",) * _WINDOW_ROUNDS
    frozen.routine_round_codecs = ("F",)
    return measured, frozen


def _simulate_client(
    protocol: _WZProtocol, delta: torch.Tensor, client_id: int, round_id: int,
    setup: LoadedSetup, save_dir: Path, *, measured: bool,
) -> None:
    """Run one client round, then clear mapped features before committing its raw replacement."""
    try:
        simulate_compression(protocol, delta, client_id, round_id, setup.manager, save_dir, {}, (), ())
    finally:
        if measured:
            codec = protocol.last_trained_codec.get(client_id)
            if isinstance(codec, _WZRoundCodec):
                codec.quantizer.encoder_history_values = ()
                if isinstance(codec, SampledRoundCodec):
                    codec.encoder_training_history_values = ()
    if measured and setup.raw_history is not None:
        setup.raw_history.commit(client_id, delta)


def _run_case(
    plan: RunPlan, label: str, seed: int, experiment_identity: dict[str, Any], setup: LoadedSetup,
) -> None:
    """Run all thirty clients for one codec/seed and publish the measured completion artifact."""
    case_dir = _case_dir(plan, label, seed)
    completion = case_dir / "complete.json"
    expected_identity = _complete_identity(experiment_identity, plan, label, seed)
    if completion.exists():
        records.read_completed_case(case_dir, expected_identity=expected_identity)
        return
    assert not case_dir.exists(), (
        f"Case has partial output and will not be implicitly recovered: {case_dir}."
    )

    measured_ids = tuple(plan.client_ids)
    measured_set = frozenset(measured_ids)
    assert measured_ids == tuple(sorted(measured_ids)), "client_ids must be in ascending order."
    assert measured_set <= set(range(_NUM_CLIENTS)), f"Invalid measured client_ids: {measured_ids}."
    assert setup.trace.cfg.num_clients == _NUM_CLIENTS
    assert set(setup.protocol.last_trained_codec) == set(range(_NUM_CLIENTS)), (
        "Loaded setup is missing an original O codec for at least one client."
    )

    case_dir.mkdir(parents=True)
    unmeasured_dir = case_dir / "unmeasured"
    token = plan.codecs[label]
    measured_protocol, frozen_protocol = _case_protocols(setup, token)
    case_metadata = expected_identity["case"]

    for round_id, deltas in setup.trace.stream(_START_ROUND, _START_ROUND + _WINDOW_ROUNDS - 1, setup.checkpoint):
        print(f"CASE {label} seed={seed} round={round_id}: 30 clients, 10 measured", flush=True)
        assert len(deltas) == _NUM_CLIENTS, (
            f"Trace round {round_id} yielded {len(deltas)} clients; expected {_NUM_CLIENTS}."
        )
        for client_id, delta in enumerate(deltas):
            if torch.device(plan.fit_device).type == "cuda":
                torch.cuda.set_device(torch.device(plan.fit_device))
            set_global_seed(codec_seed(seed, round_id, client_id))
            protocol = measured_protocol if client_id in measured_set else frozen_protocol
            save_dir = case_dir if client_id in measured_set else unmeasured_dir
            if client_id in measured_set:
                _simulate_client(protocol, delta, client_id, round_id, setup, save_dir, measured=True)
            else:
                codec = protocol.create_round_codec(round_id, client_id)
                record = codec.create_r_record(round_id, client_id)
                codec.pre_encode_training_steps(delta)
                reconstruction = decode_frozen_o(codec, delta)
                protocol.after_decode(reconstruction.detach().cpu(), record, codec)
                record.append_record_to_csv(save_dir)
                codec.release_round_resources()

    records.validate_case_records(case_dir / "compression_records.csv", case_metadata)
    _write_json(completion, {"identity": expected_identity})


def run_plan(plan: RunPlan, plan_path: Path) -> None:
    """Write the guarded manifest, then execute serial cases and memory-gated pairs."""
    identity = _prepare_output(plan, plan_path)

    def validate_completion(label: str, seed: int) -> None:
        case_dir = _case_dir(plan, label, seed)
        expected_identity = _complete_identity(identity, plan, label, seed)
        records.read_completed_case(case_dir, expected_identity=expected_identity)

    def command(case: tuple[str, int]) -> tuple[str, ...]:
        label, seed = case
        return (sys.executable, "-u", "-m", "Experiments.S_codec.run", str(plan_path.resolve()),
                "--case", label, "--seed", str(seed))

    def pending(case: tuple[str, int]) -> bool:
        label, seed = case
        case_dir = _case_dir(plan, label, seed)
        completion = case_dir / "complete.json"
        if completion.exists():
            validate_completion(label, seed)
            return False
        assert not case_dir.exists(), f"Case has partial output and will not be implicitly recovered: {case_dir}."
        return True

    for group in _scheduled_cases(plan):
        active = tuple(case for case in group if pending(case))
        if not active:
            continue
        if len(active) == 1:
            subprocess.run(command(active[0]), cwd=_REPO_ROOT, check=True)
            validate_completion(*active[0])
            continue
        memory_needed = 2 * plan.parallel_worker_memory_mib + 2048
        if _available_memory_mib() < memory_needed:
            print(f"Memory gate: {len(active)} workers require {memory_needed} MiB available; "
                  "running this pair serially.", flush=True)
            for case in active:
                subprocess.run(command(case), cwd=_REPO_ROOT, check=True)
                validate_completion(*case)
            continue
        print(f"Memory gate passed: launching {active[0][0]}/{active[0][1]} and "
              f"{active[1][0]}/{active[1][1]}.", flush=True)
        processes: list[subprocess.Popen[bytes]] = []
        try:
            processes.extend(subprocess.Popen(command(case), cwd=_REPO_ROOT) for case in active)
            statuses: list[int | None] = [None] * len(processes)
            while any(status is None for status in statuses):
                statuses = [process.poll() for process in processes]
                if any(status not in (None, 0) for status in statuses):
                    raise RuntimeError(f"Parallel case group failed with exit codes {statuses}: {active}.")
                time.sleep(0.2)
            for process in processes:
                process.wait()
            for label, seed in active:
                validate_completion(label, seed)
        except BaseException:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                process.wait()
            raise


def run_one_case(plan: RunPlan, label: str, seed: int) -> None:
    """Load one fresh setup and execute the internal codec/seed worker."""
    manifest_path = plan.output_root / "test_config.json"
    assert manifest_path.is_file(), f"Missing parent test_config.json: {manifest_path}."
    stored_identity = json.loads(manifest_path.read_text())["identity"]
    assert label in plan.codecs and seed in plan.seeds, f"Unknown internal case: {label}/seed{seed}."
    parsed = parse_configurable_name(plan.codecs[label], "round codec")
    options = parsed.options
    history_size = int(options.get("encoder_history", 0))
    needs_raw_history = history_size > 0 and parsed.name != "T"
    trace_identity, setup_identity = _setup_identity(plan)
    with TemporaryDirectory(prefix="s_codec_encoder_history_") if needs_raw_history else nullcontext(None) as temporary:
        raw_history = None
        if temporary is not None:
            manifest = setup_identity["manifest"]
            checkpoint_path = plan.setup_root / manifest["client_checkpoints"][0]
            checkpoint_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
            raw_history = RawEncoderHistory(
                Path(temporary), capacity=history_size, vector_size=checkpoint_payload["vector_size"],
                client_ids=tuple(plan.client_ids),
            )
            del checkpoint_payload
        setup = load_setup(plan.setup_root, plan.fit_device, raw_history=raw_history)
        if parsed.name == "T":
            assert plan.t_setup_root is not None
            t_manifest = setup_identity["t_manifest"]
            assert t_manifest["trace"] == setup.trace.identity(), "T setup FL trajectory differs from O setup."
            assert len(t_manifest["client_checkpoints"]) == 30
            setup.parents = {client: load_codec(plan.t_setup_root / path, setup.manager.get_slices())
                             for client, path in enumerate(t_manifest["client_checkpoints"])}
        identity = _experiment_identity(plan, trace_identity, setup_identity)
        mismatched = records.identity_mismatches(identity, stored_identity)
        assert not mismatched, f"Experiment identity changed before case {label}/seed{seed}: {mismatched}."
        _run_case(plan, label, seed, identity, setup)


def main() -> None:
    """Run an S-codec experiment plan or its internal isolated case worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--case", type=str)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    plan = load_run_plan(plan_path)
    if (args.case is None) != (args.seed is None):
        parser.error("--case and --seed must be supplied together.")
    if args.case is None:
        run_plan(plan, plan_path)
    else:
        run_one_case(plan, args.case, args.seed)


if __name__ == "__main__":
    main()
