from pathlib import Path
from typing import Any

import pytest

from Experiments.S_codec import run
from Experiments.S_codec.config import RunPlan


def _plan(tmp_path: Path, *, groups: tuple[tuple[str, str], ...] = (("O", "T"),)) -> RunPlan:
    return RunPlan(
        name="schedule", output_root=tmp_path, setup_root=tmp_path, setup_plan=tmp_path / "setup.json",
        t_setup_root=tmp_path, codecs={"O": "O|x=1", "S": "S|x=1", "T": "T|x=1"},
        parallel_groups=groups,
    )


def test_parallel_groups_schedule_once_per_seed_without_losing_cases(tmp_path: Path) -> None:
    plan = _plan(tmp_path)

    scheduled = run._scheduled_cases(plan)

    assert scheduled == tuple(
        pair for seed in plan.seeds for pair in ((("O", seed), ("T", seed)), (("S", seed),))
    )
    assert sorted(case for group in scheduled for case in group) == sorted(plan.cases)


def test_run_plan_falls_back_to_serial_when_memory_gate_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _plan(tmp_path)
    monkeypatch.setattr(run, "_prepare_output", lambda *_: {})
    monkeypatch.setattr(run, "_available_memory_mib", lambda: 100)
    monkeypatch.setattr(run, "_complete_identity", lambda *_: {})
    launched: list[tuple[str, ...]] = []
    monkeypatch.setattr(run.subprocess, "run", lambda cmd, **_: launched.append(cmd))
    monkeypatch.setattr(run.records, "read_completed_case", lambda *_args, **_kwargs: None)

    run.run_plan(plan, tmp_path / "plan.json")

    assert len(launched) == len(plan.cases)


def test_fast_plan_launches_each_of_36_cases_once_with_light_pair_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_path = Path(run.__file__).with_name("plans") / "tailored_transfer_fast_svhn_20261111.json"
    plan = run.load_run_plan(plan_path).model_copy(update={"output_root": tmp_path})
    monkeypatch.setattr(run, "_prepare_output", lambda *_: {})
    monkeypatch.setattr(run, "_available_memory_mib", lambda: 100_000)
    monkeypatch.setattr(run, "_complete_identity", lambda *_: {})
    completed: list[Path] = []
    monkeypatch.setattr(run.records, "read_completed_case", lambda path, **_: completed.append(path))
    serial: list[tuple[str, ...]] = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, **_: serial.append(command))
    parallel: list[tuple[str, ...]] = []

    class SuccessfulProcess:
        def poll(self) -> int:
            return 0

        def wait(self) -> int:
            return 0

        def terminate(self) -> None:
            raise AssertionError("Successful workers must not be terminated.")

    def popen(command: tuple[str, ...], **_: Any) -> SuccessfulProcess:
        parallel.append(command)
        return SuccessfulProcess()

    monkeypatch.setattr(run.subprocess, "Popen", popen)

    run.run_plan(plan, plan_path)

    assert len(completed) == len(plan.cases) == 36
    assert len({path for path in completed}) == 36
    assert len(parallel) == len(plan.seeds) * 2
    assert len(serial) == 36 - len(parallel)
    assert all("history" not in command[command.index("--case") + 1] for command in parallel)
    assert {command[command.index("--case") + 1] for command in parallel} == {"O", "T"}


def test_parallel_failure_terminates_and_waits_for_peer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _plan(tmp_path)
    monkeypatch.setattr(run, "_prepare_output", lambda *_: {})
    monkeypatch.setattr(run, "_available_memory_mib", lambda: 100_000)
    monkeypatch.setattr(run, "_complete_identity", lambda *_: {})
    monkeypatch.setattr(run.records, "read_completed_case", lambda *_args, **_kwargs: None)

    class FakeProcess:
        status: int | None
        terminated: bool
        waited: bool

        def __init__(self, status: int | None) -> None:
            self.status = status
            self.terminated = False
            self.waited = False

        def poll(self) -> int | None:
            return self.status

        def terminate(self) -> None:
            self.terminated = True
            self.status = -15

        def wait(self) -> int:
            self.waited = True
            return self.status if self.status is not None else 0

    processes = [FakeProcess(1), FakeProcess(None)]
    pending = iter(processes)
    monkeypatch.setattr(run.subprocess, "Popen", lambda *_args, **_kwargs: next(pending))

    with pytest.raises(RuntimeError, match="Parallel case group failed"):
        run.run_plan(plan, tmp_path / "plan.json")

    # The first process is already finished; its peer must be terminated and reaped.
    assert processes[0].waited
    assert processes[1].terminated and processes[1].waited


def test_second_spawn_failure_reaps_first_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _plan(tmp_path)
    monkeypatch.setattr(run, "_prepare_output", lambda *_: {})
    monkeypatch.setattr(run, "_available_memory_mib", lambda: 100_000)
    monkeypatch.setattr(run, "_complete_identity", lambda *_: {})

    class LiveProcess:
        terminated: bool
        waited: bool

        def __init__(self) -> None:
            self.terminated = False
            self.waited = False

        def poll(self) -> int | None:
            return -15 if self.terminated else None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self) -> int:
            self.waited = True
            return -15

    process = LiveProcess()
    spawns = 0

    def popen(*_args: Any, **_kwargs: Any) -> LiveProcess:
        nonlocal spawns
        spawns += 1
        if spawns == 2:
            raise OSError("spawn failed")
        return process

    monkeypatch.setattr(run.subprocess, "Popen", popen)

    with pytest.raises(OSError, match="spawn failed"):
        run.run_plan(plan, tmp_path / "plan.json")

    assert process.terminated and process.waited
