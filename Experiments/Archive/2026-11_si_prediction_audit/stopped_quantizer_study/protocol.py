"""Keep history age, retention and feedback fixed while ordinary O/T codecs vary SI."""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from FL_code.cancer_protocol.bin_coder import coded_rounds  # Register the ordinary transport codecs.
from FL_code.FL_core.codec import Access, BaseRoundCodec, CompressionRecord
from FL_code.cancer_protocol.cancer_protocol import WZCancerProtocol
from FL_code.cancer_protocol.history import CompressedReconstructionHistory, HistoryEntry


class _PastRoundHistory(CompressedReconstructionHistory):
    """Serve five completed rounds from a six-slot ledger to both server and own-client decoders.

    The extra slot preserves the oldest past round while earlier clients commit current updates.
    Own decoded feedback is an explicit setup grant; both SI views read the same retained values.
    """

    active_round: int | None = None

    def view(self, access: Access, client_id: int) -> dict[int, tuple[HistoryEntry, ...]]:
        """Exclude every current/future update, then select own or all clients in fixed order."""
        if access is Access.NONE:
            return {}
        assert self.active_round is not None, "History-value SI needs the active decoding round."
        clients = (client_id,) if access is Access.TEMPORAL_TOO else tuple(sorted(self._server))
        return {
            client: tuple(entry for entry in self._server[client] if entry.round_id < self.active_round)[-5:]
            for client in clients
        }


class HistoryValueProtocol(WZCancerProtocol):
    """Experiment-only O/T protocol with identical causal history and granted own feedback."""

    protocol_name: ClassVar[str] = "wz_history_value"

    def allocate_training_histories(self) -> None:
        """Retain one extra current-round slot without changing the five-round replay prefix."""
        self._recons_history = _PastRoundHistory(6, self.sd_slices)
        self.histories = (self._recons_history,)

    def create_round_codec(self, round_id: int, client_id: int) -> BaseRoundCodec:
        """Set the strict-past cutoff before either trained or frozen SI is read."""
        assert isinstance(self._recons_history, _PastRoundHistory)
        self._recons_history.active_round = round_id
        return super().create_round_codec(round_id, client_id)

    def after_decode(self, reconst: torch.Tensor, record: CompressionRecord, round_codec: BaseRoundCodec) -> None:
        """Grant only each client's own decoded feedback under the same policy for O and T."""
        self._recons_history.commit(reconst, record, Access.TEMPORAL_TOO)

    def config_snapshot(self) -> dict[str, Any]:
        """Record the causal SI and uncharged feedback assumptions in case reuse identity."""
        return super().config_snapshot() | {
            "history_value_semantics": 1,
            "si_rounds": "five_strictly_previous_rounds_no_current_round_clients",
            "own_feedback": "decoded_reconstruction_granted_to_own_client_without_downlink_charge",
            "initial_history": "plan_initial_si_shared_for_both_methods",
            "comparison_scope": "oracle_source_coding_on_raw_FL_trajectory_not_compressed_FL_accuracy",
        }
