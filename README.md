# Federated-learning gradient compression

Research into a two-step pipeline: learned Wyner–Ziv quantization produces symbols, then a conditional entropy coder transports them. Decoder-available side information determines which priors are legitimate. Full-SI rANS measurements are oracle transport, with context and target-fitted prior weights granted at both endpoints.

- [FL_code](FL_code/) contains the federated runner, quantizers, history storage, and transports.
- [S_codec](Experiments/S_codec/README.md) runs matched O/S/T checkpoint-based comparisons.
- [Protocol_test](Experiments/Protocol_test/README.md) supplies deterministic replay, detached supervision, records, plots, and RD metrics.
- [Reports](Experiments/Reports/README.md) indexes completed studies and compact evidence. Historical source is recoverable through archive tags; see [retention](Experiments/Reports/RETENTION.md).
- `tests/` and colocated `test_*.py` files check the current implementation.
- `_/` holds ignored local inputs and expensive trained setup checkpoints. `.venv` is the shared environment symlink.

Run from the repository root:

```bash
.venv/bin/python -m FL_code.run_fl --help
.venv/bin/python -m pytest -q
```

The default protocol is `wz_cancer_warm`; `--protocol wz_cancer` selects cold training. Current O/S/T defaults use a 256-wide encoder with five own-client history vectors and the squared prior excess-rate penalty. See the [history-default comparison](Experiments/Reports/2026-11_history_default/README.md) and [penalty study](Experiments/Reports/2026-11_prior_excess_penalty/README.md) for their distinct evidence and limitations.

Thesis and paper sources remain under `Thesis_doc/` and `Paper_doc/`.
