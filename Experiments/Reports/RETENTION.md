# Retention and source recovery

Consolidated on 21 November 2026. The working tree retains the implementation, reusable replay tools, current tests, research reports, and compact numeric evidence. Completed experiment runners, copied source trees, trial/configuration sweeps, duplicate figures, raw per-round records, extracted arrays, logs, databases, obsolete pretrained weights and caches were removed from the working tree. Git history was preserved.

## Source snapshots

- `archive/consolidation-source-2026-11`: merged implementation and the complete previously tracked experiment/archive tree, recovered SI audit, and formerly ignored local tests before cleanup. Original paths include `Experiments/Archive/`, `Experiments/Protocol_test/Archive_final_experiment_reports/`, `Experiments/SvT/`, `Experiments/SI_probe/`, `Experiments/slepian_wolf/`, and `Experiments/statistical_relation_boosting/`.
- `archive/classical-si-screen-2026-11`: classical screen source, pinned vendor code/licenses, manifests, and report versions with the original pre-penalty implementation.
- `archive/history-default-analysis-2026-11`: adds `Experiments/SvT/history_default_report.py`, the analysis that produced the retained matched-window tables.
- `archive/client-encoder-history-2026-11`: the earlier history/width/selection study's original implementation and plans.

Inspect one historical file without restoring it:

```bash
git show archive/consolidation-source-2026-11:Experiments/SvT/decompose.py
```

To rerun a study with its historical imports intact, use a detached checkout outside the main tree:

```bash
git worktree add --detach /tmp/fl-wz-study archive/consolidation-source-2026-11
```

Supply the shared environment and original dataset/setup paths, inspect the historical configuration, and use a fresh named output. Original dependencies, numerical policy, device, and decoder-SI grants still matter. Historical tests can reference removed APIs; they are not part of the current suite. Long experiments still use the detached supervisor.

## Reading historical reports

Each dated investigation preserves its original scientific claims and limitations. Source/configuration/raw-output paths and commands in those documents refer to the historical layout at the snapshot, even where the original prose says those files are retained locally. Source links point into Git history when the file is no longer in this tree. Current report links and navigation use this directory. Missing original measurements are not reconstructed or inferred.

Full raw artifacts were never all committed. Regenerating discarded weights, prediction inputs, per-client/round details, or training records requires replay; an archive tag does not restore ignored artifacts. The compact tables support their stated aggregate arithmetic, not arbitrary new analyses. Historical exclusion rules and transport assumptions remain distinct; do not combine their curves with the latest full-SI comparison.

## Local exceptions

The ignored `_/data/s_codec/setup_{svhn,t_svhn}_{20261019,20261113}/` setups remain because training them is expensive and active replay plans consume them. The two identical server checkpoints share one inode, retaining both required paths without duplicate storage. Treat published setup artifacts as immutable.

The SVHN dataset, shared `.venv` symlink, local editor/agent configuration, and reference material remain local inputs. Completed run trees, extracted SI tensors, temporary run moves, and redundant sampled-study output copies were discarded after preserving reports. Paper/thesis sources were outside this cleanup.

At consolidation, no active experiment was interrupted, no new research training was run, and no remote ref was changed. All local feature branches were merged and published ancestry was connected while retaining the integrated tree.

The owner subsequently requested that all publishable author, committer and archive tagger identities use `HosseinOutward <hossenmsignin@gmail.com>`. That metadata-only history rewrite preserves original trees, messages, dates and mapped parents; identical historical commits can coalesce. Live source links use the corrected commit IDs. Original abbreviated commit IDs inside dated prose remain historical provenance; stable archive tag names provide current access. Publication of rewritten public history requires explicit remote-tip leases. Shared machine Git/SSH configuration remains unchanged; only this repository has its own author identity.
