"""Check packet-aware accounting and explicitly selected historical report inputs."""

from typing import Any

import numpy as np
import pytest

from .analyze_distortion_gap_controls import mean_curve
from .postprocess_received_raw_acq_ld05_five_seed_confirmation import measured_size_record
from Experiments.Protocol_test.rd_metrics import wmape_to_db


@pytest.mark.parametrize("sample_packet_included", [True, False])
@pytest.mark.parametrize("remove_sample", [True, False])
@pytest.mark.parametrize("metadata_adjusted", [True, False])
def test_counterfactual_removes_the_recorded_acquisition_once(
    sample_packet_included: bool, remove_sample: bool, metadata_adjusted: bool,
) -> None:
    """Packet rates include the wrapper; historical symbol-only rates need a metadata proxy."""
    record: dict[str, Any] = dict(
        model_size=1024, meta_data_size=64 / 2**20, sample_metadata_size=128 / 2**20,
        sample_coder_rate=3.0, server_si_rans_stage_rates=[5.0 if sample_packet_included else 4.0, 1.0],
        stage_wmapes=[10.0, 5.0],
    )
    if sample_packet_included:
        record["sample_payload_rate"] = 4.0
    rates, errors = mean_curve(
        [{"record": record}], remove_sample=remove_sample, metadata_adjusted=metadata_adjusted,
        sample_packet_included=sample_packet_included,
    )
    expected = np.array([1.0, 2.0])
    if not remove_sample:
        expected += 4.0 if sample_packet_included else 3.0
    if metadata_adjusted:
        expected += 0.5
        if not sample_packet_included and not remove_sample:
            expected += 1.0
    np.testing.assert_allclose(rates, expected)
    np.testing.assert_allclose(errors, wmape_to_db(np.array([10.0, 5.0])))


@pytest.mark.parametrize("sample_packet_included", [True, False])
def test_measured_size_adds_only_metadata_missing_from_the_recorded_rate(sample_packet_included: bool) -> None:
    """Fresh packet rates already include sample metadata; retained symbol-only inputs do not."""
    stages = [5.0 if sample_packet_included else 4.0, 1.0]
    record = dict(model_size=1024, meta_data_size=64 / 2**20,
                  sample_metadata_size=128 / 2**20, server_si_rans_stage_rates=stages)
    adjusted = measured_size_record({"record": record}, sample_packet_included=sample_packet_included)
    assert adjusted["server_si_rans_stage_rates"] == pytest.approx([5.5, 1.0])
    assert adjusted["measured_size_metadata_bpf"] == pytest.approx(0.5 if sample_packet_included else 1.5)
    assert record["server_si_rans_stage_rates"] == [5.0 if sample_packet_included else 4.0, 1.0]


def test_packet_metadata_adjustment_accepts_an_oracle_record_without_sampling() -> None:
    """An O record adds its ordinary metadata without requiring sample measurements."""
    record = dict(model_size=1024, meta_data_size=64 / 2**20,
                  server_si_rans_stage_rates=[1.0, 1.0], stage_wmapes=[10.0, 5.0])
    adjusted = measured_size_record({"record": record})
    rates, _ = mean_curve([{"record": record}], metadata_adjusted=True)
    assert adjusted["server_si_rans_stage_rates"] == pytest.approx([1.5, 1.0])
    np.testing.assert_allclose(rates, [1.5, 2.5])
